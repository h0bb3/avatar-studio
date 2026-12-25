/**
 * Avatar Studio — Browser-tab end of the MCP WebSocket relay (bridge/tab-relay.cjs).
 * Modeled after BoardLab's hardened bridge client.
 */

import { INSTRUCTIONS, READS, TOOLS } from './schema.js';

export const HOME_URL = 'https://h0bb3.github.io/avatar-studio/';
export const DEFAULT_PUBLIC_URL = 'wss://vibedit.app/AvatarStudio/ws';

/**
 * Browser storage belongs to an origin, not a page. On *.github.io every Pages
 * site of the same account shares one origin, so room codes are kept in memory
 * only and never persisted to storage.
 */
export function isSharedOrigin(hostname = globalThis.location?.hostname) {
  return /(^|\.)github\.io\.?$/i.test(String(hostname || ''));
}

export function relayUrl(search = globalThis.location?.search ?? '') {
  const given = new URLSearchParams(search).get('bridge');
  if (given) {
    try {
      const u = new URL(given);
      if (
        (u.protocol === 'ws:' || u.protocol === 'wss:') &&
        (u.hostname === 'localhost' || u.hostname === '127.0.0.1' || u.hostname === '[::1]')
      ) {
        return u.href;
      }
    } catch {
      /* ignore invalid override */
    }
  }
  const host = String(globalThis.location?.hostname || '').toLowerCase();
  if (host === 'localhost' || host === '127.0.0.1' || host === '[::1]') {
    const proto = globalThis.location?.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${globalThis.location.host}/AvatarStudio/ws`;
  }
  return DEFAULT_PUBLIC_URL;
}

export const addressFor = (wsUrl, code) =>
  wsUrl.replace(/^ws/, 'http').replace(/\/ws\/?$/, '/mcp/') + code;

/** Generate a 144-bit random URL-safe room code (24 base64url characters). */
export function newCode() {
  const bytes = crypto.getRandomValues(new Uint8Array(18));
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_');
}

const PNG_PREFIX = 'data:image/png;base64,';

/**
 * Convert a tool handler result into MCP CallTool content blocks.
 * PNG data URLs become `{ type: 'image', data, mimeType: 'image/png' }`.
 */
export function toContent(answer) {
  if (!answer?.ok) {
    return {
      isError: true,
      content: [{ type: 'text', text: String(answer?.error ?? 'The command failed.') }],
    };
  }
  const r = answer.result;
  if (typeof r === 'string' && r.startsWith(PNG_PREFIX)) {
    return {
      content: [{ type: 'image', data: r.slice(PNG_PREFIX.length), mimeType: 'image/png' }],
    };
  }
  if (r && typeof r === 'object') {
    const pngField =
      typeof r.png === 'string' && r.png.startsWith(PNG_PREFIX)
        ? 'png'
        : typeof r.dataUrl === 'string' && r.dataUrl.startsWith(PNG_PREFIX)
          ? 'dataUrl'
          : null;
    if (pngField) {
      const { [pngField]: png, ...rest } = r;
      const content = [{ type: 'image', data: png.slice(PNG_PREFIX.length), mimeType: 'image/png' }];
      if (Object.keys(rest).length > 0) {
        content.push({ type: 'text', text: JSON.stringify(rest) });
      }
      return { content };
    }
  }
  return { content: [{ type: 'text', text: JSON.stringify(r ?? null) }] };
}

export const QUIET_MS = 20_000;

export function activity(b, now = Date.now()) {
  if (b?.status !== 'on') return null;
  if (b.busy > 0) {
    return {
      busy: true,
      text: `An AI agent is ${READS.has(b.running) ? 'inspecting' : 'updating'} the avatar · ${b.running}`,
      until: null,
    };
  }
  if (b.last && now - b.last.at < QUIET_MS) {
    return {
      busy: false,
      text: `AI agent connected · last: ${b.last.name}${b.last.ok ? '' : ' (refused)'}`,
      until: b.last.at + QUIET_MS,
    };
  }
  return null;
}

const RETRY_S = [1, 2, 5, 10, 30];
const CODE_RE = /^[A-Za-z0-9_-]{20,64}$/;

export function createBridge({
  run,
  tools = TOOLS,
  instructions = INSTRUCTIONS,
  onChange = () => {},
  onToolEvent = () => {},
  url = relayUrl(),
  keySuffix = '',
  shared = isSharedOrigin(),
}) {
  const KEY_CODE = `avatar-studio.bridge.code${keySuffix}`;
  const KEY_ON = `avatar-studio.bridge.on${keySuffix}`;

  // Who holds the room code drives this tab. Never persist or read it on shared
  // origins like h0bb3.github.io, and purge any leftover value from storage.
  const read = (k) => {
    if (shared) return null;
    try {
      return globalThis.localStorage?.getItem(k) ?? null;
    } catch {
      return null;
    }
  };
  const write = (k, v) => {
    if (shared) return;
    try {
      if (v === null) globalThis.localStorage?.removeItem(k);
      else globalThis.localStorage?.setItem(k, v);
    } catch {
      /* ignore */
    }
  };

  let codeRemoved = false;
  if (shared) {
    try {
      codeRemoved =
        globalThis.localStorage?.getItem(KEY_CODE) !== null &&
        globalThis.localStorage?.getItem(KEY_ON) === '1';
      globalThis.localStorage?.removeItem(KEY_CODE);
      globalThis.localStorage?.removeItem(KEY_ON);
    } catch {
      /* ignore */
    }
  }

  let code = read(KEY_CODE);
  if (!CODE_RE.test(code ?? '')) {
    code = newCode();
    write(KEY_CODE, code);
  }

  let ws = null;
  let wanted = false;
  let attempt = 0;
  let timer = null;
  const state = {
    status: 'off',
    note: '',
    calls: 0,
    last: null,
    seenAt: null,
    busy: 0,
    running: null,
    recent: [],
  };

  const view = () => ({
    ...state,
    code,
    url,
    address: addressFor(url, code),
    wanted,
    tabOnly: shared,
    codeRemoved,
  });
  const changed = () => onChange(view());

  function openSocket() {
    clearTimeout(timer);
    if (!wanted) return;
    state.status = 'connecting';
    state.note = 'Connecting to MCP relay…';
    changed();

    const sock = new WebSocket(url);
    ws = sock;

    sock.addEventListener('open', () => {
      if (sock !== ws) return;
      sock.send(
        JSON.stringify({
          type: 'hello',
          code,
          instructions,
          tools: tools.map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema ?? t.input,
          })),
        }),
      );
    });

    sock.addEventListener('message', async (ev) => {
      if (sock !== ws) return;
      let msg;
      try {
        msg = JSON.parse(String(ev.data));
      } catch {
        return;
      }
      if (msg.type === 'ready') {
        attempt = 0;
        state.status = 'on';
        state.note = `Connected (relay ${msg.version || '0.1'})`;
        changed();
        return;
      }
      if (msg.type === 'seen') {
        state.seenAt = Date.now();
        changed();
        return;
      }
      if (msg.type === 'replaced') {
        wanted = false;
        write(KEY_ON, '0');
        state.status = 'off';
        state.note = 'Replaced by another tab using the same address.';
        changed();
        return;
      }
      if (msg.type === 'call') {
        state.busy += 1;
        state.running = msg.name;
        changed();
        const t0 = globalThis.performance ? performance.now() : Date.now();
        let answer;
        try {
          answer = await run(msg.name, msg.arguments || {});
        } catch (err) {
          answer = { ok: false, error: err?.message || String(err) };
        }
        const t1 = globalThis.performance ? performance.now() : Date.now();
        const ms = Math.round(t1 - t0);
        state.busy = Math.max(0, state.busy - 1);
        state.running = null;
        state.calls += 1;
        state.last = { name: msg.name, ok: !!answer?.ok, at: Date.now(), ms };
        state.recent = [...state.recent.slice(-11), state.last];
        changed();
        onToolEvent({ name: msg.name, arguments: msg.arguments || {}, answer, ms });
        if (sock === ws && sock.readyState === WebSocket.OPEN) {
          sock.send(JSON.stringify({ type: 'result', id: msg.id, ...toContent(answer) }));
        }
      }
    });

    sock.addEventListener('close', (ev) => {
      if (sock !== ws) return;
      ws = null;
      if (!wanted) {
        state.status = 'off';
        state.note = 'Disconnected.';
        changed();
        return;
      }
      const delay = RETRY_S[Math.min(attempt++, RETRY_S.length - 1)];
      state.status = 'error';
      state.note = `Disconnected (${ev.code || 'network'}). Retrying in ${delay} s…`;
      changed();
      timer = setTimeout(openSocket, delay * 1000);
    });
  }

  function connect() {
    wanted = true;
    write(KEY_ON, '1');
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    attempt = 0;
    openSocket();
  }

  function disconnect() {
    wanted = false;
    write(KEY_ON, '0');
    clearTimeout(timer);
    if (ws) {
      const s = ws;
      ws = null;
      s.close(1000, 'user disconnect');
    }
    state.status = 'off';
    state.note = 'Disconnected.';
    changed();
  }

  function rotateCode() {
    const wasOn = wanted;
    disconnect();
    code = newCode();
    write(KEY_CODE, code);
    state.calls = 0;
    state.last = null;
    state.recent = [];
    changed();
    if (wasOn) connect();
  }

  if (read(KEY_ON) === '1') {
    queueMicrotask(() => connect());
  }

  return {
    state: view,
    status: () => state.status,
    mcpUrl: () => addressFor(url, code),
    connect,
    disconnect,
    rotateCode,
  };
}
