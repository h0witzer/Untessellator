/**
 * watchstandAuto.mjs — the studio's auto-paint on the WatchStand meshes, scored against the real STEP.
 *
 * Usage:  node test/watchstandAuto.mjs
 *
 * test/watchstand.mjs scores segmentations of the three WatchStand 3MFs by surface recovery: a truth
 * face counts as recovered when a region of the same primitive type fits its defining parameters
 * (greedy, largest region first). This runs the studio's auto-paint (js/autoPaint.js) on each and scores
 * its groups, as they are typed and fitted, the same way.
 *
 * It is one hand-made real part, not a benchmark: read it as a check that gains measured elsewhere survive
 * outside them, next to the group count a user would see.
 */

import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { load3MF } from './load3mf.mjs';
import { parseStepFaces, STEP_TO_PRIMITIVE } from './parseStep.mjs';
import { preparePaintPositions } from '../js/paintCore.js';
import { autoPaint } from '../js/autoPaint.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const FIX = join(HERE, 'fixtures');
const DEG = 180 / Math.PI;
const RAD_TOL = 0.03, ANG_TOL = 5, CONE_TOL = 2;   // test/watchstand.mjs's tolerances

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const dirAngle = (a, b) => Math.acos(Math.min(1, Math.abs(dot(a, b)))) * DEG;
function matches(truth, fit) {
  const want = STEP_TO_PRIMITIVE[truth.type];
  if (want !== fit.type || !fit.params) return false;
  const p = fit.params;
  if (want === 'plane') return truth.axis ? dirAngle(truth.axis, p.normal) < ANG_TOL : true;
  if (want === 'cylinder') {
    if (Math.abs(p.radius - truth.radius) / truth.radius > RAD_TOL) return false;
    return truth.axis ? dirAngle(truth.axis, p.axis) < ANG_TOL : true;
  }
  if (want === 'cone') {
    if (Math.abs(p.halfAngle * DEG - truth.halfAngle * DEG) > CONE_TOL) return false;
    return truth.axis ? dirAngle(truth.axis, p.axis) < ANG_TOL : true;
  }
  if (want === 'sphere') return Math.abs(p.radius - truth.radius) / truth.radius <= RAD_TOL;
  return false;
}

const PARTS = process.argv.includes('--medium') ? ['WatchStandMedium'] : ['WatchStandCoarse', 'WatchStandMedium', 'WatchStandFine'];
const { faces: truthFaces } = parseStepFaces(join(FIX, 'WatchStandTruth.step'));

for (const part of PARTS) {
  const t0 = performance.now();
  const { positions } = load3MF(join(FIX, `${part}.3mf`));
  const mesh = preparePaintPositions(positions);
  const { facets } = mesh;
  const result = await autoPaint(mesh);
  // Each group as it was typed and fitted, then truth faces matched greedily, largest group first.
  const pool = result.groups.filter((g) => g.fit).map((g) => ({ type: g.kind, params: g.fit.params, size: g.tris.length }))
    .sort((a, b) => b.size - a.size);
  const used = new Set();
  const recovered = {}, total = {};
  for (const truth of truthFaces) {
    const key = STEP_TO_PRIMITIVE[truth.type] ?? truth.type;
    total[key] = (total[key] || 0) + 1;
    for (let i = 0; i < pool.length; i++) {
      if (used.has(i) || !matches(truth, pool[i])) continue;
      used.add(i);
      recovered[key] = (recovered[key] || 0) + 1;
      break;
    }
  }
  const rec = Object.values(recovered).reduce((a, b) => a + b, 0);
  const kinds = ['plane', 'cylinder', 'cone', 'sphere', 'torus'].filter((k) => total[k])
    .map((k) => `${k} ${recovered[k] || 0}/${total[k]}`).join('  ');
  console.log(`${part.padEnd(17)} ${facets.count} tris  ${result.groups.length} groups  recovered ${rec}/${truthFaces.length}   ${kinds}   ${((performance.now() - t0) / 1000).toFixed(1)} s`);
}
