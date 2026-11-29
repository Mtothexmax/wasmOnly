// Samples stats.render.gpu_ms (per pass + timeline) for a few seconds and prints medians / p90.
// Usage: node tools/gpu-sample.mjs [--ms 4000] [--every 100] [--label text]   (CDP_PORT / --port like bridge.mjs)
// Each sample is one completed timestamp measurement; the timeline gaps (untimed work between
// passes) are listed too, so "frame - total" can be pinned to a place in the frame.
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const ms = Number(opt('--ms', 4000));
const every = Number(opt('--every', 100));
const label = opt('--label', '');
const port = opt('--port', process.env.CDP_PORT || '9222');
const bridge = path.join(path.dirname(fileURLToPath(import.meta.url)), 'bridge.mjs');

const expr = `(() => { const s0 = window.engine.call('stats'); const s = s0.result || s0; const r = s.render; return JSON.stringify({ g: r.gpu_ms, w: r.width, h: r.height, fade: r.solid_fade_draws, p: r.pacing && { skipped: r.pacing.skipped, late: r.pacing.late } }); })()`;
const NAMES = ['cull', 'shadow', 'opaque', 'blend', 'hiz', 'composite', 'slow', 'fade', 'bloom'];
const rows = [];
let lastSamples = -1;
const t0 = Date.now();
let first, last;
while (Date.now() - t0 < ms) {
  const out = execFileSync('node', [bridge, 'eval', expr, '--port', port], { encoding: 'utf8' });
  let v = JSON.parse(out);
  if (typeof v === 'string') v = JSON.parse(v);
  if (v.result) v = typeof v.result === 'string' ? JSON.parse(v.result) : v.result;
  first ??= v; last = v;
  if (v.g && v.g.samples !== lastSamples) { lastSamples = v.g.samples; rows.push(v); }
  await new Promise((r) => setTimeout(r, every));
}
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const res = { label, samples: rows.length, size: `${last.w}x${last.h}`, solid_fade_draws: last.fade, skipped: (last.p?.skipped ?? 0) - (first.p?.skipped ?? 0), late: (last.p?.late ?? 0) - (first.p?.late ?? 0) };
for (const k of [...NAMES, 'post', 'total', 'frame']) {
  const a = rows.map((r) => r.g[k] || 0);
  if (a.some((x) => x > 0)) res[k] = { p50: +q(a, 0.5).toFixed(2), p90: +q(a, 0.9).toFixed(2) };
}
// untimed gaps: sort timed passes by begin, gap = next.begin - prev.end
const gaps = {};
for (const r of rows) {
  const tl = (r.g.timeline || []).map((t, i) => ({ n: NAMES[i], b: t[0], e: t[1] })).filter((t) => t.e > 0).sort((a, b) => a.b - b.b);
  for (let i = 1; i < tl.length; i++) (gaps[`${tl[i - 1].n}->${tl[i].n}`] ??= []).push(tl[i].b - tl[i - 1].e);
}
res.gaps = Object.fromEntries(Object.entries(gaps).map(([k, a]) => [k, { p50: +q(a, 0.5).toFixed(2), p90: +q(a, 0.9).toFixed(2) }]));
console.log(JSON.stringify(res));
