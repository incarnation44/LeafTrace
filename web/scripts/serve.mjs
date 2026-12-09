// 로컬 확인용 정적 서버. public/_headers의 헤더(COOP/COEP 등)를 Cloudflare처럼 붙인다.
//   node scripts/serve.mjs [폴더=dist] [포트=8788]
import { createServer } from 'node:http';
import { readFileSync, statSync } from 'node:fs';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webmanifest': 'application/manifest+json',
  '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml',
};

/** Cloudflare _headers 형식(경로 줄 + 들여쓴 "이름: 값" 줄)을 읽는다. */
export function parseHeaders(text) {
  const rules = [];
  let cur = null;
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim() || line.trim().startsWith('#')) continue;
    if (!/^\s/.test(line)) {
      cur = { pattern: line.trim(), headers: {} };
      rules.push(cur);
    } else if (cur) {
      const i = line.indexOf(':');
      cur.headers[line.slice(0, i).trim()] = line.slice(i + 1).trim();
    }
  }
  return rules;
}

export function headersFor(rules, path) {
  const out = {};
  for (const r of rules) {
    const re = new RegExp(`^${r.pattern.replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`);
    if (re.test(path)) Object.assign(out, r.headers);
  }
  return out;
}

export function startServer(dir, port = 8788) {
  const root = resolve(dir);
  let rules = [];
  try { rules = parseHeaders(readFileSync(join(root, '_headers'), 'utf8')); } catch { /* 없음 */ }
  const server = createServer((req, res) => {
    let urlPath;
    try { urlPath = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch { res.writeHead(400).end('bad request'); return; }
    let file = normalize(join(root, urlPath));
    if (!file.startsWith(root + sep) && file !== root) { res.writeHead(403).end(); return; }
    try { if (statSync(file).isDirectory()) file = join(file, 'index.html'); } catch { /* 아래에서 404 */ }
    let body;
    try { body = readFileSync(file); } catch { res.writeHead(404).end('not found'); return; }
    res.writeHead(200, {
      'Content-Type': TYPES[extname(file)] || 'application/octet-stream',
      'Content-Length': body.length,
      ...headersFor(rules, urlPath),
    });
    res.end(body);
  });
  return new Promise((ok) => server.listen(port, '127.0.0.1', () => ok(server)));
}

/**
 * 이 파일을 node로 직접 실행했는지. `file://${경로}`로 비교하면 Windows(C:\\…, 역슬래시)와
 * 공백·한글이 든 경로에서 어긋나므로 pathToFileURL로 만든 주소끼리 비교한다.
 */
export function isMainModule(metaUrl, argv1, options = undefined) {
  if (!argv1) return false;
  return metaUrl === pathToFileURL(argv1, options).href;
}

if (isMainModule(import.meta.url, process.argv[1])) {
  const dir = process.argv[2] || 'dist';
  const port = Number(process.argv[3] || 8788);
  startServer(dir, port).then(() => console.log(`http://127.0.0.1:${port}/`));
}
