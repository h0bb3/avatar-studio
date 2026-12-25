// Standalone HTTP + WebSocket server for Avatar Studio MCP relay:
//   GET  /healthz                  liveness check JSON
//   GET  {BASE}/health             liveness check JSON
//   GET  {BASE}                    relay info JSON
//   WS   {BASE}/ws                 browser tab WebSocket connection
//   POST {BASE}/mcp/:code          Streamable HTTP MCP endpoint for a live browser tab
//   GET  /* (SERVE_STATIC=1)       serves ../dist with safe path containment

import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';

const require = createRequire(import.meta.url);
const { createRelay, VERSION } = require('./tab-relay.cjs');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_STATIC_ROOT = path.resolve(__dirname, '..', 'dist');
const MAX_BODY_BYTES = 32 * 1024 * 1024;
const MAX_WS_PAYLOAD = 32 * 1024 * 1024;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
};

export function clientAddress(trustProxy = [], header = 'cf-connecting-ip') {
  const trusted = new net.BlockList();
  for (const t of trustProxy) {
    const [a, bits, more] = String(t).trim().split('/');
    const type = net.isIPv4(a) ? 'ipv4' : net.isIPv6(a) ? 'ipv6' : null;
    const max = type === 'ipv4' ? 32 : 128;
    if (!type || more !== undefined || (bits !== undefined && !(/^\d+$/.test(bits) && Number(bits) <= max))) {
      throw new Error(`TRUST_PROXY: ${t} is not a valid address or CIDR range`);
    }
    if (bits === undefined) trusted.addAddress(a, type);
    else trusted.addSubnet(a, Number(bits), type);
  }
  const plain = (ip) => String(ip ?? '').trim().replace(/^::ffff:(?=\d+\.\d+\.\d+\.\d+$)/i, '');
  const name = String(header).toLowerCase();
  return (req) => {
    const peer = plain(req.socket?.remoteAddress);
    const v = net.isIP(peer);
    if (trustProxy.length && v && trusted.check(peer, v === 6 ? 'ipv6' : 'ipv4')) {
      const sent = req.headers[name];
      const client = plain(Array.isArray(sent) ? '' : sent);
      if (net.isIP(client)) return client;
    }
    return peer;
  };
}

function readJsonBody(req, res, maxBytes = MAX_BODY_BYTES) {
  return new Promise((resolve) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        if (!res.headersSent) {
          res.writeHead(413, { 'Content-Type': 'application/json' });
          res.end('{"error":"body too large"}');
        }
        req.destroy();
        resolve(null);
      } else {
        chunks.push(chunk);
      }
    });
    req.on('end', () => {
      if (res.writableEnded) return resolve(null);
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end('{"jsonrpc":"2.0","error":{"code":-32700,"message":"Parse error"},"id":null}');
        resolve(null);
      }
    });
    req.on('error', () => resolve(null));
  });
}

function serveStaticFile(req, res, urlPath, rootDir) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath);
  } catch {
    res.writeHead(400, { 'Content-Type': 'application/json' });
    res.end('{"error":"malformed URL encoding"}');
    return;
  }
  if (decoded.includes('\0') || decoded.includes('\\')) {
    res.writeHead(400, { 'Content-Type': 'application/json' });
    res.end('{"error":"invalid path"}');
    return;
  }
  const rel = decoded === '/' ? 'index.html' : decoded.replace(/^\/+/, '');
  const parts = rel.split('/');
  if (parts.some((p) => p === '..' || p === '.' || p.startsWith('.'))) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
    return;
  }
  if (!fs.existsSync(rootDir)) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"static root not found"}');
    return;
  }
  const realRoot = fs.realpathSync(rootDir);
  const candidate = path.resolve(realRoot, rel);
  if (candidate !== realRoot && !candidate.startsWith(realRoot + path.sep)) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
    return;
  }
  if (!fs.existsSync(candidate)) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
    return;
  }
  let realFile;
  try {
    realFile = fs.realpathSync(candidate);
  } catch {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
    return;
  }
  if (!realFile.startsWith(realRoot + path.sep) || !fs.statSync(realFile).isFile()) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
    return;
  }
  const ext = path.extname(realFile).toLowerCase();
  const mime = MIME_TYPES[ext] || 'application/octet-stream';
  const data = fs.readFileSync(realFile);
  res.writeHead(200, {
    'Content-Type': mime,
    'Content-Length': data.length,
    'Cache-Control': 'no-cache',
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'SAMEORIGIN',
  });
  res.end(req.method === 'HEAD' ? undefined : data);
}

function makeHostChecker(allowedHosts = []) {
  const extra = new Set(allowedHosts.map((h) => String(h).trim().toLowerCase()).filter(Boolean));
  return (req) => {
    const raw = req.headers.host;
    if (!raw || typeof raw !== 'string') return false;
    let hostname;
    try {
      hostname = new URL(`http://${raw}`).hostname.toLowerCase();
    } catch {
      return false;
    }
    if (hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]') return true;
    if (hostname === 'vibedit.app' || hostname === 'avatar-studio.vibedit.app') return true;
    return extra.has(hostname);
  };
}

export function start({
  port = 8791,
  host = '127.0.0.1',
  base = '/AvatarStudio',
  serveStatic = false,
  staticRoot = DEFAULT_STATIC_ROOT,
  trustProxy = [],
  clientIpHeader = 'cf-connecting-ip',
  allowedHosts = [],
  relayOptions = {},
} = {}) {
  const prefix = base.replace(/\/+$/, '').toLowerCase();
  const getClientIp = clientAddress(trustProxy, clientIpHeader);
  const isAllowedHost = makeHostChecker(allowedHosts);

  const relay = createRelay({
    clientIp: getClientIp,
    maxMessageBytes: MAX_BODY_BYTES,
    ...relayOptions,
  });

  const wss = new WebSocketServer({
    noServer: true,
    maxPayload: MAX_WS_PAYLOAD,
  });

  // Simple per-IP WS connection rate limiter (burst cap of 30 upgrades / minute)
  const wsHits = new Map();
  const sweep = setInterval(() => {
    const cutoff = Date.now() - 60_000;
    for (const [ip, times] of wsHits) {
      const kept = times.filter((t) => t > cutoff);
      if (kept.length) wsHits.set(ip, kept);
      else wsHits.delete(ip);
    }
  }, 60_000);
  sweep.unref?.();

  function tooManyWs(req) {
    const ip = getClientIp(req) || 'unknown';
    const now = Date.now();
    const list = (wsHits.get(ip) || []).filter((t) => now - t < 60_000);
    if (list.length >= 60) return true;
    list.push(now);
    wsHits.set(ip, list);
    return false;
  }

  function sendHealth(res) {
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    res.end(
      JSON.stringify({
        ok: true,
        service: 'avatar-studio-bridge',
        version: VERSION,
        connected_tabs: relay.connectedTabs(),
      }),
    );
  }

  const server = http.createServer(async (req, res) => {
    let url;
    try {
      url = new URL(req.url || '/', 'http://127.0.0.1');
    } catch {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end('{"error":"bad request"}');
      return;
    }

    const cleanPath = url.pathname.replace(/\/+$/, '') || '/';
    const lowerPath = cleanPath.toLowerCase();

    if (lowerPath === '/healthz' || lowerPath === `${prefix}/health`) {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405, { 'Content-Type': 'application/json', Allow: 'GET, HEAD' });
        res.end('{"error":"method not allowed"}');
        return;
      }
      return sendHealth(res);
    }

    if (lowerPath === prefix && (req.method === 'GET' || req.method === 'HEAD')) {
      return relay.info(req, res);
    }

    if (lowerPath === `${prefix}/mcp` || lowerPath.startsWith(`${prefix}/mcp/`)) {
      if (!isAllowedHost(req)) {
        res.writeHead(403, { 'Content-Type': 'application/json' });
        res.end('{"error":"disallowed Host header"}');
        return;
      }
      if (req.headers.origin && !relay.allowedOrigin(req.headers.origin)) {
        res.writeHead(403, { 'Content-Type': 'application/json' });
        res.end('{"error":"origin not allowed"}');
        return;
      }
      const code = cleanPath.slice(prefix.length + '/mcp'.length).replace(/^\//, '');
      if (req.method === 'POST') {
        const body = await readJsonBody(req, res, MAX_BODY_BYTES);
        if (!body) return;
        req.body = body;
      }
      return relay.handleMcp(req, res, code || null);
    }

    if (serveStatic && (req.method === 'GET' || req.method === 'HEAD')) {
      return serveStaticFile(req, res, url.pathname, staticRoot);
    }

    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end('{"error":"not found"}');
  });

  server.on('upgrade', (req, socket, head) => {
    let cleanPath;
    try {
      cleanPath = new URL(req.url || '/', 'http://127.0.0.1').pathname.replace(/\/+$/, '').toLowerCase();
    } catch {
      socket.write('HTTP/1.1 400 Bad Request\r\n\r\n');
      socket.destroy();
      return;
    }
    if (cleanPath !== `${prefix}/ws` || tooManyWs(req)) {
      socket.write('HTTP/1.1 404 Not Found\r\n\r\n');
      socket.destroy();
      return;
    }
    wss.handleUpgrade(req, socket, head, (ws) => relay.acceptBrowser(ws, req));
  });

  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => {
      server.removeListener('error', reject);
      const addr = server.address();
      resolve({
        port: addr.port,
        host,
        base,
        relay,
        server,
        close: () =>
          new Promise((done) => {
            relay.close();
            clearInterval(sweep);
            wss.close();
            server.closeAllConnections?.();
            server.close(() => done());
          }),
      });
    });
  });
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const origins = (process.env.ORIGINS || '').split(',').map((s) => s.trim()).filter(Boolean);
  const trustProxy = (process.env.TRUST_PROXY || '').split(',').map((s) => s.trim()).filter(Boolean);
  const allowedHosts = (process.env.ALLOWED_HOSTS || '').split(',').map((s) => s.trim()).filter(Boolean);
  const port = Number(process.env.PORT || 8791);
  const host = process.env.HOST || '127.0.0.1';
  const base = process.env.BASE || '/AvatarStudio';
  const serveStatic = process.env.SERVE_STATIC === '1';

  start({
    port,
    host,
    base,
    serveStatic,
    trustProxy,
    allowedHosts,
    ...(process.env.CLIENT_IP_HEADER ? { clientIpHeader: process.env.CLIENT_IP_HEADER } : {}),
    relayOptions: {
      ...(origins.length ? { origins } : {}),
      allowLocal: process.env.ALLOW_LOCAL === '1',
    },
  }).then((s) => {
    console.log(
      `Avatar Studio bridge v${VERSION} listening on http://${s.host}:${s.port}${s.base}` +
        ` (WS ${s.base}/ws, MCP ${s.base}/mcp/<code>, health /healthz & ${s.base}/health)` +
        `${serveStatic ? ` (static dist at http://${s.host}:${s.port}/)` : ''}`,
    );

    let shuttingDown = false;
    const shutdown = (sig) => {
      if (shuttingDown) return;
      shuttingDown = true;
      console.log(`Received ${sig}, shutting down Avatar Studio bridge...`);
      s.close().then(() => process.exit(0));
    };
    process.on('SIGINT', () => shutdown('SIGINT'));
    process.on('SIGTERM', () => shutdown('SIGTERM'));
  });
}
