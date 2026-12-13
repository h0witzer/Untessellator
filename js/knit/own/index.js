/**
 * knit/own/index.js — our own engine for the knitter, in place of the OpenCASCADE module: pass it where knit/index.js
 * takes `oc` (knitSolid, repairGroups, writeStep) and every build, check and write goes to knit/own (build.js: the
 * record; check.js: rust/brep's checker and writer). Nothing of OCCT is loaded.
 *
 *   const eng = await loadOwn();
 *   const { solid, report, names } = knitSolid(eng, payload, options);
 *   const step = writeStep(eng, solid, { names, part });
 */
import { loadBrep } from '../brep.js';
import { loadSsi } from '../ssi.js';
import { buildTopo } from './build.js';
import * as check from './check.js';

let loading = null;

export function loadOwn() {
  loading ??= (async () => {
    const [brep] = await Promise.all([loadBrep(), loadSsi().catch(() => null)]);
    return { own: { buildTopo, ...check }, brep };
  })();
  loading.catch(() => { loading = null; });   // a failed load is tried again by the next caller
  return loading;
}
