import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import WebSocket from 'ws';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { start } from '../server.js';
import { INSTRUCTIONS, READS, TOOLS } from '../../src/api/schema.js';
import { addressFor, isSharedOrigin, newCode, relayUrl, toContent } from '../../src/api/bridge.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RELAY_SRC = fs.readFileSync(path.resolve(__dirname, '../tab-relay.cjs'), 'utf8');

// Minimal valid 1x1 transparent PNG
const SAMPLE_PNG_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const SAMPLE_PNG_DATA_URL = `data:image/png;base64,${SAMPLE_PNG_B64}`;

async function withServer(opts, fn) {
  const srv = await start({ port: 0, host: '127.0.0.1', ...opts });
  const baseUrl = `http://127.0.0.1:${srv.port}`;
  const wsUrl = `ws://127.0.0.1:${srv.port}/AvatarStudio/ws`;
  try {
    await fn({ srv, baseUrl, wsUrl });
  } finally {
    await srv.close();
  }
}

async function createMcpClient(url) {
  const client = new Client({ name: 'avatar-studio-test-client', version: '1.0.0' });
  const transport = new StreamableHTTPClientTransport(new URL(url));
  await client.connect(transport);
  return {
    client,
    close: async () => {
      await client.close();
    },
  };
}

function connectTab(wsUrl, code, { origin = 'https://avatar-studio.vibedit.app', onCall } = {}) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl, origin ? { headers: { Origin: origin } } : undefined);
    let settled = false;
    ws.on('open', () => {
      ws.send(
        JSON.stringify({
          type: 'hello',
          code,
          instructions: INSTRUCTIONS,
          tools: TOOLS,
        }),
      );
    });
    ws.on('message', async (raw) => {
      const msg = JSON.parse(raw.toString('utf8'));
      if (msg.type === 'ready' && !settled) {
        settled = true;
        resolve({ ws, ready: msg });
        return;
      }
      if (msg.type === 'call' && typeof onCall === 'function') {
        const answer = await onCall(msg.name, msg.arguments || {});
        if (answer !== undefined) {
          ws.send(JSON.stringify({ type: 'result', id: msg.id, ...toContent(answer) }));
        }
      }
    });
    ws.on('close', (closeCode, reason) => {
      if (!settled) {
        settled = true;
        reject(Object.assign(new Error(`WS closed: ${closeCode} ${reason.toString()}`), { closeCode }));
      }
    });
    ws.on('error', (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
  });
}

test('tab-relay.cjs has zero fs or child_process usage', () => {
  assert.doesNotMatch(RELAY_SRC, /require\s*\(\s*['"](node:)?(fs|child_process)['"]\s*\)/);
  assert.doesNotMatch(RELAY_SRC, /child_process/);
});

test('schema defines 16 tools and bridge helpers follow security rules', () => {
  assert.equal(TOOLS.length, 16);
  const expectedNames = [
    'get_state',
    'list_presets',
    'apply_preset',
    'set_identity',
    'set_appearance',
    'set_hair',
    'set_eyewear',
    'set_expressions',
    'speak_text',
    'upload_photos',
    'fit_avatar_from_photos',
    'set_photo_albedo_strength',
    'set_studio',
    'render_image',
    'export_glb',
    'apply_recipe',
  ];
  assert.deepEqual(
    TOOLS.map((t) => t.name),
    expectedNames,
  );
  for (const t of TOOLS) {
    assert.equal(typeof t.description, 'string');
    assert.ok(t.description.length > 10);
    assert.equal(t.inputSchema?.type, 'object');
  }
  assert.ok(READS.has('get_state'));
  assert.ok(READS.has('list_presets'));
  assert.ok(READS.has('render_image'));

  const code = newCode();
  assert.match(code, /^[A-Za-z0-9_-]{24}$/);
  assert.equal(isSharedOrigin('h0bb3.github.io'), true);
  assert.equal(isSharedOrigin('avatar-studio.vibedit.app'), false);
  assert.equal(isSharedOrigin('localhost'), false);
  assert.equal(addressFor('wss://vibedit.app/AvatarStudio/ws', code), `https://vibedit.app/AvatarStudio/mcp/${code}`);
  assert.equal(relayUrl('?bridge=ws://127.0.0.1:8791/AvatarStudio/ws'), 'ws://127.0.0.1:8791/AvatarStudio/ws');

  const imgContent = toContent({ ok: true, result: { png: SAMPLE_PNG_DATA_URL, camera: 'bust' } });
  assert.equal(imgContent.content[0].type, 'image');
  assert.equal(imgContent.content[0].mimeType, 'image/png');
  assert.equal(imgContent.content[0].data, SAMPLE_PNG_B64);
  assert.equal(JSON.parse(imgContent.content[1].text).camera, 'bust');
});

test('avatar_status disconnected, connect, tools/list, JSON & PNG round-trip, disconnect cleanup', async () => {
  await withServer({ relayOptions: { allowLocal: false } }, async ({ baseUrl, wsUrl }) => {
    const code = newCode();
    const mcpUrl = `${baseUrl}/AvatarStudio/mcp/${code}`;

    // Health endpoints
    const h1 = await fetch(`${baseUrl}/healthz`);
    assert.equal(h1.status, 200);
    assert.equal((await h1.json()).connected_tabs, 0);
    const h2 = await fetch(`${baseUrl}/AvatarStudio/health`);
    assert.equal(h2.status, 200);

    const mcp = await createMcpClient(mcpUrl);
    try {
      // 1. Disconnected status before browser connects
      const statusBefore = await mcp.client.callTool({ name: 'avatar_status', arguments: {} });
      const parsedBefore = JSON.parse(statusBefore.content[0].text);
      assert.equal(parsedBefore.connected, false);
      assert.equal(parsedBefore.mode, 'tab-relay');
      assert.equal(parsedBefore.tools, 1);

      const listBefore = await mcp.client.listTools();
      assert.deepEqual(
        listBefore.tools.map((t) => t.name),
        ['avatar_status'],
      );

      // 2. Connect browser tab
      const tab = await connectTab(wsUrl, code, {
        origin: 'https://avatar-studio.vibedit.app',
        onCall: (name, args) => {
          if (name === 'get_state') {
            return { ok: true, result: { presetId: 'nordicStudio', verts: 73955, tris: 85346 } };
          }
          if (name === 'render_image') {
            return {
              ok: true,
              result: {
                png: SAMPLE_PNG_DATA_URL,
                camera: args.camera || 'default',
                width: args.width || 640,
                height: args.height || 640,
              },
            };
          }
          return { ok: false, error: `unexpected tool ${name}` };
        },
      });

      // 3. Connected status & tools/list exposes avatar_status + all 16 tools
      const statusConnected = await mcp.client.callTool({ name: 'avatar_status', arguments: {} });
      const parsedConnected = JSON.parse(statusConnected.content[0].text);
      assert.equal(parsedConnected.connected, true);
      assert.equal(parsedConnected.tools, 17);

      const listAfter = await mcp.client.listTools();
      const names = listAfter.tools.map((t) => t.name);
      assert.equal(names.length, 17);
      assert.equal(names[0], 'avatar_status');
      for (const tool of TOOLS) {
        assert.ok(names.includes(tool.name), `missing tool ${tool.name}`);
      }

      // 4. JSON tool call round-trip
      const stateRes = await mcp.client.callTool({ name: 'get_state', arguments: {} });
      assert.equal(stateRes.isError, undefined);
      const stateJson = JSON.parse(stateRes.content[0].text);
      assert.equal(stateJson.presetId, 'nordicStudio');
      assert.equal(stateJson.verts, 73955);

      // 5. PNG image tool call round-trip
      const imgRes = await mcp.client.callTool({
        name: 'render_image',
        arguments: { camera: 'threeQuarterL', width: 512, height: 512 },
      });
      assert.equal(imgRes.isError, undefined);
      assert.equal(imgRes.content[0].type, 'image');
      assert.equal(imgRes.content[0].mimeType, 'image/png');
      assert.equal(imgRes.content[0].data, SAMPLE_PNG_B64);
      const meta = JSON.parse(imgRes.content[1].text);
      assert.equal(meta.camera, 'threeQuarterL');
      assert.equal(meta.width, 512);

      // 6. Disconnect cleanup
      const closed = new Promise((r) => tab.ws.once('close', r));
      tab.ws.close(1000, 'test complete');
      await closed;

      // Brief yield so server processes WS close event
      await new Promise((r) => setTimeout(r, 30));

      const statusAfter = await mcp.client.callTool({ name: 'avatar_status', arguments: {} });
      const parsedAfter = JSON.parse(statusAfter.content[0].text);
      assert.equal(parsedAfter.connected, false);
      assert.equal(parsedAfter.tools, 1);

      const errAfter = await mcp.client.callTool({ name: 'get_state', arguments: {} });
      assert.equal(errAfter.isError, true);
    } finally {
      await mcp.close();
    }
  });
});

test('large multi-MB payload round-trip for upload_photos and export_glb', async () => {
  await withServer({ relayOptions: { allowLocal: false } }, async ({ baseUrl, wsUrl }) => {
    const code = newCode();
    const mcpUrl = `${baseUrl}/AvatarStudio/mcp/${code}`;

    // ~4 MB base64 photo payload and ~4 MB base64 GLB response
    const bigPhoto = 'A'.repeat(4 * 1024 * 1024);
    const bigGlb = 'B'.repeat(4 * 1024 * 1024);

    const tab = await connectTab(wsUrl, code, {
      origin: 'https://h0bb3.github.io',
      onCall: (name, args) => {
        if (name === 'upload_photos') {
          return {
            ok: true,
            result: {
              received: args.photos.length,
              bytes: args.photos[0].dataUrl.length,
            },
          };
        }
        if (name === 'export_glb') {
          return {
            ok: true,
            result: {
              filename: args.filename || 'avatar.glb',
              includeMorphs: args.includeMorphs !== false,
              base64: bigGlb,
            },
          };
        }
        return { ok: false, error: 'unexpected' };
      },
    });

    const mcp = await createMcpClient(mcpUrl);
    try {
      const up = await mcp.client.callTool({
        name: 'upload_photos',
        arguments: {
          photos: [{ name: 'front.jpg', dataUrl: bigPhoto, mimeType: 'image/jpeg', viewHint: 'front' }],
        },
      });
      assert.equal(up.isError, undefined);
      const upJson = JSON.parse(up.content[0].text);
      assert.equal(upJson.received, 1);
      assert.equal(upJson.bytes, bigPhoto.length);

      const glb = await mcp.client.callTool({
        name: 'export_glb',
        arguments: { includeMorphs: true, filename: 'test-avatar.glb' },
      });
      assert.equal(glb.isError, undefined);
      const glbJson = JSON.parse(glb.content[0].text);
      assert.equal(glbJson.filename, 'test-avatar.glb');
      assert.equal(glbJson.base64.length, bigGlb.length);
    } finally {
      await mcp.close();
      tab.ws.close(1000);
    }
  });
});

test('Origin allowlist blocks disallowed and missing origins when allowLocal is false', async () => {
  await withServer({ relayOptions: { allowLocal: false } }, async ({ baseUrl, wsUrl }) => {
    const code = newCode();

    // Disallowed WS origin -> 4403
    await assert.rejects(
      () => connectTab(wsUrl, code, { origin: 'https://evil.example' }),
      (err) => err.closeCode === 4403,
    );

    // Localhost WS origin rejected when allowLocal is false -> 4403
    await assert.rejects(
      () => connectTab(wsUrl, code, { origin: 'http://localhost:5173' }),
      (err) => err.closeCode === 4403,
    );

    // Missing Origin rejected when allowLocal is false -> 4403
    await assert.rejects(
      () => connectTab(wsUrl, code, { origin: '' }),
      (err) => err.closeCode === 4403,
    );

    // Disallowed HTTP Origin on MCP endpoint -> 403
    const badHttp = await fetch(`${baseUrl}/AvatarStudio/mcp/${code}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: 'https://evil.example',
      },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
    });
    assert.equal(badHttp.status, 403);

    // Allowed h0bb3.github.io origin succeeds
    const okTab = await connectTab(wsUrl, code, { origin: 'https://h0bb3.github.io' });
    okTab.ws.close(1000);
  });
});

test('invalid room code returns 404, batch JSON-RPC returns 400, non-POST returns 405', async () => {
  await withServer({ relayOptions: { allowLocal: false } }, async ({ baseUrl }) => {
    // Invalid / too short code
    const badShort = await fetch(`${baseUrl}/AvatarStudio/mcp/short`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
    });
    assert.equal(badShort.status, 404);

    // Missing code
    const missingCode = await fetch(`${baseUrl}/AvatarStudio/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
    });
    assert.equal(missingCode.status, 404);

    // Valid code format with batch request -> 400
    const code = newCode();
    const batch = await fetch(`${baseUrl}/AvatarStudio/mcp/${code}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify([{ jsonrpc: '2.0', id: 1, method: 'tools/list' }]),
    });
    assert.equal(batch.status, 400);

    // GET on MCP endpoint -> 405
    const wrongMethod = await fetch(`${baseUrl}/AvatarStudio/mcp/${code}`, { method: 'GET' });
    assert.equal(wrongMethod.status, 405);
  });
});

test('timeout handling returns isError for unanswered tool call', async () => {
  await withServer(
    { relayOptions: { allowLocal: false, callTimeoutMs: 120 } },
    async ({ baseUrl, wsUrl }) => {
      const code = newCode();
      const mcpUrl = `${baseUrl}/AvatarStudio/mcp/${code}`;

      // Connect tab that intentionally ignores tool calls
      const tab = await connectTab(wsUrl, code, {
        origin: 'https://avatar-studio.vibedit.app',
        onCall: () => undefined,
      });

      const mcp = await createMcpClient(mcpUrl);
      try {
        const res = await mcp.client.callTool({ name: 'get_state', arguments: {} });
        assert.equal(res.isError, true);
        assert.match(res.content[0].text, /timed out/i);
      } finally {
        await mcp.close();
        tab.ws.close(1000);
      }
    },
  );
});
