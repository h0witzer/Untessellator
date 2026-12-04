/**
 * autoPaint.mjs — js/autoPaint.js on mesh files, headless: its groups by type, supergroups and timings, and, with
 * --against <dir>, how they compare with untessellator-rs's report for the same file (<dir>/<name>.json, written by
 * `untessellator <file.stl> -o <dir>`), the code it was ported from.
 *
 * Usage:  node test/autoPaint.mjs <file.stl> [<file.stl> ...] [--against <dir>] [--tol <mm>] [--json <out dir>]
 *
 * The comparison is by group: each side's groups as (type, triangle count, supergroup or not), matched as multisets.
 * The mesh is read as untessellator-rs reads it (float32, not centred), so the two see the same coordinates.
 */

import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';
import { preparePaintPositions } from '../js/paintCore.js';
import { autoPaint } from '../js/autoPaint.js';
import { outline } from '../js/outlineSmooth.js';

const args = process.argv.slice(2);
const flag = (name) => { const i = args.indexOf(name); if (i < 0) return null; const v = args[i + 1]; args.splice(i, 2); return v; };
const AGAINST = flag('--against');
const TOL = flag('--tol');
const JSON_OUT = flag('--json');
if (!args.length) { console.error('usage: node test/autoPaint.mjs <file.stl> ... [--against <dir>] [--tol <mm>] [--json <dir>]'); process.exit(2); }
if (JSON_OUT) mkdirSync(JSON_OUT, { recursive: true });

/** Triangle soup in float32 values, from a binary or ASCII STL. */
function readStl(path) {
  const buf = readFileSync(path);
  const n = buf.length >= 84 ? buf.readUInt32LE(80) : 0;
  if (buf.length === 84 + 50 * n) {
    const P = new Float64Array(n * 9);
    for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) P[t * 9 + k] = buf.readFloatLE(84 + 50 * t + 12 + 4 * k);
    return P;
  }
  const vs = [...buf.toString('utf8').matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)].map((m) => [+m[1], +m[2], +m[3]]);
  return Float64Array.from(Float32Array.from(vs.flat()));
}

const TYPES = ['plane', 'cylinder', 'cone', 'sphere', 'torus', 'freeform'];
const key = (type, triangles, shared) => `${type ?? 'freeform'} ${triangles}${shared ? ' (shared)' : ''}`;
let same = 0, compared = 0;
for (const file of args) {
  const name = basename(file).replace(/\.stl$/i, '');
  const positions = readStl(file);
  const t0 = performance.now();
  const prepared = preparePaintPositions(positions);
  let onRel;
  if (TOL) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < positions.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], positions[i + k]); hi[k] = Math.max(hi[k], positions[i + k]); }
    onRel = Math.max(1e-5, Number(TOL) / Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]));
  }
  const r = await autoPaint(prepared, { onRel });
  const secs = (performance.now() - t0) / 1000;
  const types = Object.fromEntries(TYPES.map((t) => [t, 0]));
  for (const g of r.groups) types[g.kind ?? 'freeform']++;
  const line = outline(r.ctx, r.owner);
  console.log(`${name}: ${positions.length / 9} triangles, ${r.groups.length} groups in ${secs.toFixed(2)} s: `
    + `${TYPES.map((t) => `${types[t]} ${t}`).join(', ')}; ${r.supergroups.length} supergroups; fills ${r.fills}, `
    + `second opinions ${r.secondOpinions}, absorbed ${r.absorbed}, joined ${r.joined}, unpainted ${r.unpainted}; `
    + `outline ${line.turns.toFixed(2)} turns, ${line.length.toFixed(1)} long`);
  if (JSON_OUT) {
    writeFileSync(join(JSON_OUT, `${name}.json`), JSON.stringify({
      input: basename(file), triangles: positions.length / 9, seconds: secs, types,
      groups: r.groups.map((g) => ({ id: g.id, type: g.kind, typedBy: g.typedBy, triangles: g.tris.length,
                                     surface: g.fit?.params ?? null, deviation: g.maxDeviation, supergroup: g.supergroup })),
      supergroups: r.supergroups.map((s) => ({ type: s.surface.type, members: s.members, deviation: s.maxDeviation })),
    }));
  }
  if (!AGAINST) continue;
  const path = join(AGAINST, `${name}.json`);
  if (!existsSync(path)) { console.log(`  (no ${path} to compare with)`); continue; }
  const rs = JSON.parse(readFileSync(path, 'utf8'));
  const mine = r.groups.map((g) => key(g.kind, g.tris.length, g.supergroup !== null)).sort();
  const theirs = rs.groups.map((g) => key(g.type, g.triangles, g.supergroup !== null)).sort();
  const left = new Map();
  for (const k of theirs) left.set(k, (left.get(k) ?? 0) + 1);
  const extra = [];
  for (const k of mine) { if (left.get(k)) left.set(k, left.get(k) - 1); else extra.push(k); }
  const missing = [...left].flatMap(([k, c]) => Array(c).fill(k));
  compared++;
  if (!extra.length && !missing.length) { same++; console.log(`  same groups as untessellator-rs (${rs.groups.length}; it took ${rs.seconds} s)`); continue; }
  console.log(`  differs from untessellator-rs (${rs.groups.length} groups: ${TYPES.map((t) => `${rs.types[t]} ${t}`).join(', ')}; `
    + `fills ${rs.fills}, second opinions ${rs.secondOpinions}, absorbed ${rs.absorbed}, joined ${rs.joined})`);
  console.log(`    only here:  ${extra.join(', ') || '-'}`);
  console.log(`    only there: ${missing.join(', ') || '-'}`);
}
if (compared) console.log(`${same} of ${compared} parts painted as untessellator-rs paints them`);
