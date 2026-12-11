/**
 * regionGrow.js — primitive-driven segmentation.
 *
 * WHY THIS EXISTS
 *
 * Crease-angle flood fill decides whether two adjacent facets belong together by
 * comparing their normals to EACH OTHER. That fails on real tessellated CAD in
 * two directions at once:
 *
 *   - Tangent-continuous faces (a fillet meeting a wall, a blend running into a
 *     plane) have a near-zero dihedral angle, so they merge no matter how low
 *     the threshold goes.
 *   - A coarsely tessellated cylinder has large dihedral angles BETWEEN ITS OWN
 *     facets, so it shatters unless the threshold is raised.
 *
 * On the WatchStand fixtures those two requirements overlap — the dihedral
 * histogram is continuous, with no separating value — so no single crease angle
 * can work, and ~41% of the mesh ends up in merged blobs.
 *
 * This module instead grows a region by testing each candidate facet against a
 * FITTED SURFACE: does its centroid lie on the surface, and does its normal
 * agree with the surface normal there? Tangency between neighbours is then
 * irrelevant — a fillet's facets simply do not lie on the adjoining plane.
 *
 * Follows the shape of Schnabel, Wahl & Klein, "Efficient RANSAC for
 * Point-Cloud Shape Detection" (2007), specialised to a connected mesh so
 * growth can use edge adjacency rather than a spatial index.
 *
 * STATUS: work in progress, harness-only — NOT wired into the browser app.
 * Scored against test/fixtures/WatchStandTruth.step (77 faces, of which 62 are
 * reachable with the primitives we have; test/oracle.mjs measures that ceiling):
 *
 *     crease-angle flood fill ............ 24/77
 *     this module, best parameters ....... 26/77
 *
 * NEGATIVE RESULT, do not redo: restoring RANSAC's "propose against the whole
 * mesh, then commit best-supported first" ordering was tried and scored WORSE
 * (14/77). Proposals grown against an unclaimed mesh over-grow across face
 * boundaries, so ranking by support hands the part to whichever candidate
 * over-grew the most. Support-ranking needs an over-growth penalty (Schnabel
 * uses an MDL-style score) before it can help here. Tightening the distance
 * tolerance does not help either — the score is flat at ~26 across a sweep of
 * tolScale 0.05-1.5 against angleTol 8-25.
 *
 * The remaining gap to 62 is commit order and seeding, not fitting: oracle.mjs
 * shows every one of the 62 analytic faces has >=10 facets lying on its exact
 * ground-truth surface, and the fitters recover a 0.5 mm radius to 1e-6 when
 * handed the right facets.
 *
 * CORRECTION — that last sentence WAS true of cylinders and false of cones.
 *
 * It had been measured on a cylinder and generalised. test/fitoracle.mjs now measures
 * it per type by handing fitRegionAs the EXACT ground-truth facets. Cones originally
 * scored 0 of 4 from perfect input — 22.34 deg for a 9.85, 86.00 for a 45, and a
 * "no measurable taper" rejection for a 59 whose patch was exactly conical.
 *
 * Root cause was in gaussMap.js, in two parts, both now fixed:
 *
 *   - The half-angle came from an R-vs-Z regression, which needs the patch to span
 *     axial extent. A narrow annular band has near-constant R, so the slope read ~0
 *     and a perfectly conical patch was rejected. It now comes from the normals,
 *     |n . axis| = sin(halfAngle), which holds on any patch however narrow.
 *   - The axis was refined by pattern search on the POSITIONAL residual, which has a
 *     degenerate minimum: a wrong axis with a compensating half-angle fits a patch
 *     more closely than the true one (measured 8.4e-4 against 4.0e-3 on the 45 deg
 *     cone), so the search actively walked away from a correct Gauss-map seed. The
 *     axis is now chosen by the variance of (n . axis), which is exactly zero on a
 *     cone's true axis and needs no weighting against anything.
 *
 * After the fix, from perfect input: 9.66 / 8.49 / 58.96 / 44.99 deg against truths of
 * 9.85 / 9.85 / 59.00 / 45.00 — 4 of 4.
 *
 * Downstream, one click each (test/paint.mjs, test/paintnet.mjs):
 *
 *     baseline paintFrom ....................... 0/4 -> 1/4   (fitter fix alone)
 *     paintFrom seeded by a learned proposer ... 1/4 -> 3/4
 *
 * The learned proposer is optional and lives behind js/seedNet.js; without it the
 * converter behaves exactly as before. It helps by replacing the initial patch that
 * the NEGATIVE RESULT above names — neighbourhood()'s plain adjacency BFS.
 *
 * Two further fixes followed from asking why cones were hard at all, given that a CAD
 * tessellator puts its vertices exactly ON the surface:
 *
 *   - Positional terms now fit WELDED VERTICES rather than facet centroids. An
 *     inscribed triangulation puts every centroid strictly inside a convex surface, by
 *     0.69% of the radius at coarse tessellation and 0.06% at fine — a density-
 *     dependent bias that does not average out. Fitting the tangent-fillet wall to
 *     centroids gave r=19.990482 for a true 20; to vertices it gives 20.000000.
 *   - The apex now comes from TANGENT-PLANE CONCURRENCY, a single 3x3 solve. Every
 *     tangent plane of a cone contains the apex, and a tessellator's triangles each
 *     carry an edge along a ruling, so their planes do too: measured |n . (apex - c)|
 *     has median 8.3e-10 on a cleanly tessellated cone. Pinning the apex removes the
 *     slide-to-infinity direction that made the positional objective degenerate.
 *
 * The apex fix mostly shows up in GROWTH, not in the final angle: because growOn now
 * tests against a correct cone from the first iteration, one click recovers 65.4%,
 * 80.7% and 100.0% of three cone faces at 100% purity, against 14.7%, 22.1% and 23.3%
 * before.
 *
 * The axis criterion is also TRIMMED, dropping the worst 20% by deviation, because a
 * variance has no resistance to outliers: a 90.6%-pure region — five foreign facets out
 * of 53 — previously swung the axis by 68 degrees. Swept across 0.05-0.4 the result is
 * flat, so the fraction only has to exceed the impurity a segmenter leaves behind.
 *
 * That 45 deg cone is still the open case: 29.58 deg of error before trimming, 6.38
 * after, against a 2 deg bar. Everything else lands inside 0.15 deg.
 *
 * Method note worth keeping: run test/fitoracle.mjs before optimising any proposer.
 * If a primitive cannot be recovered from perfect input, nothing feeding it can help.
 */

import { fitRegionAs } from './gaussMap.js';
import { dot, cross, sub, norm, normalize, eigen3 } from './meshCore.js';

const TYPES = ['plane', 'cylinder', 'cone', 'sphere', 'torus'];

/** Any unit vector perpendicular to a. Used only for the degenerate on-axis case. */
function perpOf(a) {
  const k = Math.abs(a[0]) < Math.abs(a[1])
    ? (Math.abs(a[0]) < Math.abs(a[2]) ? 0 : 2)
    : (Math.abs(a[1]) < Math.abs(a[2]) ? 1 : 2);
  const e = [0, 0, 0]; e[k] = 1;
  return normalize(cross(a, e));
}

/**
 * Signed distance to a primitive, and its unit normal at the closest point.
 * @returns {{distance:(p:number[])=>number, normal:(p:number[])=>number[]}|null}
 */
export function surfaceEval(type, p) {
  if (!p) return null;

  if (type === 'plane') {
    return {
      distance: q => dot(sub(q, p.origin), p.normal),
      normal: () => p.normal,
    };
  }

  if (type === 'cylinder') {
    const { axis, axisPoint, radius } = p;
    const radial = (q) => {
      const d = sub(q, axisPoint);
      const z = dot(d, axis);
      return [d[0] - z * axis[0], d[1] - z * axis[1], d[2] - z * axis[2]];
    };
    return {
      distance: q => norm(radial(q)) - radius,
      normal: q => normalize(radial(q)),
    };
  }

  if (type === 'cone') {
    const { axis, apex, halfAngle } = p;
    const ca = Math.cos(halfAngle), sa = Math.sin(halfAngle);
    const frame = (q) => {
      const d = sub(q, apex);
      const z = dot(d, axis);
      const r = [d[0] - z * axis[0], d[1] - z * axis[1], d[2] - z * axis[2]];
      return { z, r, rn: norm(r) };
    };
    return {
      // Perpendicular distance to the cone surface in the (r, z) half-plane.
      distance: (q) => { const f = frame(q); return f.rn * ca - f.z * sa; },
      normal: (q) => {
        const f = frame(q);
        if (f.rn < 1e-12) return axis;
        const u = [f.r[0] / f.rn, f.r[1] / f.rn, f.r[2] / f.rn];
        // Outward normal tilts away from the axis by the half-angle.
        return normalize([
          u[0] * ca - axis[0] * sa,
          u[1] * ca - axis[1] * sa,
          u[2] * ca - axis[2] * sa,
        ]);
      },
    };
  }

  if (type === 'torus') {
    const { axis, center, majorRadius, minorRadius } = p;
    // Nearest point on the tube-centre circle, then distance to the tube around it.
    const tube = (q) => {
      const d = sub(q, center);
      const z = dot(d, axis);
      const r = [d[0] - z * axis[0], d[1] - z * axis[1], d[2] - z * axis[2]];
      const rn = norm(r);
      // On the axis itself the nearest tube point is not unique; pick any radial.
      const u = rn > 1e-12 ? [r[0] / rn, r[1] / rn, r[2] / rn] : perpOf(axis);
      const c = [center[0] + majorRadius * u[0],
                 center[1] + majorRadius * u[1],
                 center[2] + majorRadius * u[2]];
      return { c, z, rn };
    };
    return {
      distance: (q) => {
        const t = tube(q);
        return norm(sub(q, t.c)) - minorRadius;
      },
      normal: (q) => {
        const t = tube(q);
        const v = sub(q, t.c);
        const vn = norm(v);
        return vn > 1e-12 ? [v[0] / vn, v[1] / vn, v[2] / vn] : axis;
      },
    };
  }

  if (type === 'sphere') {
    const { center, radius } = p;
    return {
      distance: q => norm(sub(q, center)) - radius,
      normal: q => normalize(sub(q, center)),
    };
  }

  return null;
}

const centroidOf = (facets, t) =>
  [facets.centroids[t * 3], facets.centroids[t * 3 + 1], facets.centroids[t * 3 + 2]];
const normalOf = (facets, t) =>
  [facets.normals[t * 3], facets.normals[t * 3 + 1], facets.normals[t * 3 + 2]];

/**
 * Flood outward from a seed set, accepting facets that lie on the given surface.
 *
 * @param {Set<number>} seed
 * @param {object} facets
 * @param {Map} adjacency
 * @param {string} type
 * @param {object} params
 * @param {number} tolD    max |distance| from the surface
 * @param {number} cosTolA min |cos| between facet normal and surface normal
 * @param {Uint8Array} taken  facets already committed to another region
 */
function growOn(seed, facets, adjacency, type, params, tolD, cosTolA, taken, creaseDeg = Infinity, wall = null,
                cross = null) {
  const ev = surfaceEval(type, params);
  if (!ev) return new Set();

  const fits = (t) => {
    const c = centroidOf(facets, t);
    if (Math.abs(ev.distance(c)) > tolD) return false;
    return Math.abs(dot(normalOf(facets, t), ev.normal(c))) >= cosTolA;
  };

  const region = new Set();
  const queue = [];
  for (const s of seed) if (!taken[s] && fits(s)) { region.add(s); queue.push(s); }

  while (queue.length) {
    const t = queue.pop();
    for (const e of adjacency.get(t) || []) {
      const nb = e.neighbor;
      if (taken[nb] || region.has(nb)) continue;
      // A crease (or, with `wall`, a curvature jump) is a wall, whatever the fit says, unless both
      // triangles lie exactly on the surface (`cross`: surfaceCross).
      if (blocked(t, e, creaseDeg, wall, cross)) continue;
      if (!fits(nb)) continue;
      region.add(nb);
      queue.push(nb);
    }
  }
  return region;
}

/** Small connected neighbourhood around a seed, used to propose a primitive. */
function neighbourhood(seed, adjacency, taken, want, creaseDeg = Infinity, wall = null) {
  const out = new Set([seed]);
  const queue = [seed];
  while (queue.length && out.size < want) {
    const t = queue.shift();
    for (const e of adjacency.get(t) || []) {
      if (taken[e.neighbor] || out.has(e.neighbor) || e.angle >= creaseDeg || (wall && wall(t, e))) continue;
      out.add(e.neighbor);
      queue.push(e.neighbor);
      if (out.size >= want) break;
    }
  }
  return out;
}

/**
 * CREASE BARRIER: paintFrom never grows across an edge whose dihedral angle is at or above
 * the angle for the surface being painted. A drifting refit cannot carry a fill over a sharp
 * edge, whatever the fit then says about the triangles beyond it.
 *
 * The angle depends on the type because a curved face is tessellated with real dihedrals
 * INSIDE it, while a plane has none. Measured on 80 ABC parts (test/creaseStats.mjs): the
 * within-face dihedral of planes is 0.0 at p99 on every mesher, so 2 degrees costs no reach;
 * cylinders, cones and spheres keep their full reach from about 20-30 degrees on OCCT meshes
 * but need 30 on gmsh and game-style meshes; tori need 45.
 *
 * End to end (test/fillEval.mjs --declared-only, true type, no model), clean fills went from
 * 19% to 56% on OCCT meshes, 12 to 48% on NURBS-converted, 15 to 44% on gmsh and 15 to 31%
 * on game-style meshes. Planes gained most (OCCT plane clean 8% -> 90%). Alternatives on the
 * same clicks: one 30-degree barrier for every type, 50/42/32/27%; plane 5 instead of 2,
 * 51/44/43/30%; curved types at 20 or 15 instead of 30, down to 33% on gmsh and 19% on game,
 * because those meshes put 20-30 degree dihedrals inside a single cylinder.
 * The plane angle assumes CAD-exported meshes: a noisy scan's planes are not flat to 2 degrees.
 *
 * A barrier can never see a TANGENT boundary (a fillet meeting a face), which has no crease;
 * about half the neighbouring faces of different types in ABC meet that way. Those are still
 * the surface test's job.
 */
export const CREASE_BARRIER = Object.freeze({ plane: 2, cylinder: 30, cone: 30, sphere: 30, torus: 45 });

/**
 * TANGENT BARRIER (experimental; null = off): a wall where CURVATURE jumps, for the face boundaries
 * a dihedral cannot see. A fillet meeting a cylinder tangentially has no crease, but its facets
 * curve at 1/r while the cylinder's curve at 1/R.
 *
 * `{ abs, rel, types }`: an edge is a wall for a fill of one of `types` when the facets' total
 * principal curvature |k1| + |k2| (js/curvature.js) differs by at least `rel` of the larger, and
 * that difference times the centroid spacing is at least `abs`.
 *
 * Measured by test/tangentStats.mjs on 80 ABC parts: at rel 0.8 it flags 30-42% of the smooth
 * (< 30 degree) edges between faces of different types, while putting false walls on only 1-7% of
 * edges inside cylinders, cones, spheres and tori (their recall ceilings stay 93-99% on CAD
 * meshes). On PLANES it is unusable: 12-29% false walls, because per-facet curvature is smeared
 * from the neighbouring faces near a plane's edges; the 2-degree plane crease already seals most
 * tangent junctions there.
 */
export const TANGENT_BARRIER = null;

/** The curvature-jump wall predicate (t, edge) => boolean for a fill of `type`, or null. */
export function tangentWall(facets, type, cfg) {
  if (!cfg || !facets.curvature) return null;
  if (cfg.types && !cfg.types.includes(type)) return null;
  const { k1, k2, valid } = facets.curvature;
  const C = facets.centroids;
  return (a, e) => {
    const b = e.neighbor;
    if (!valid[a] || !valid[b]) return false;
    const ka = Math.abs(k1[a]) + Math.abs(k2[a]);
    const kb = Math.abs(k1[b]) + Math.abs(k2[b]);
    const jump = Math.abs(ka - kb);
    const big = Math.max(ka, kb);
    if (!(big > 0) || jump < cfg.rel * big) return false;
    const d = Math.hypot(C[a * 3] - C[b * 3], C[a * 3 + 1] - C[b * 3 + 1], C[a * 3 + 2] - C[b * 3 + 2]);
    return jump * d >= cfg.abs;
  };
}

/**
 * LOW-POLY MESHES. Game-style meshes put 20-40 degree dihedrals inside one cylinder, and their
 * coarse facets sit further from the surface they approximate, so the CAD-tuned barrier and growth
 * tolerances stop fills short (59% incomplete). A mesh's STEP is the median dihedral of its 1-60
 * degree edges: 7.3 degrees on OCCT and NURBS meshes, 12.3 on gmsh, 22.2 on game-style meshes
 * (80 ABC parts). From a step of LOWPOLY_STEP the curved types' barrier rises to 2 x step (capped
 * at 80) and growth accepts 1.5 x step of normal deviation and 0.75 facet sizes of distance.
 *
 * test/fillEval.mjs --declared-only on the game-style copies: clean 32 -> 39%, incomplete
 * 59 -> 44%, recall p50 69 -> 96%, spill 23 -> 31%; cylinders 34 -> 39, cones 14 -> 29, spheres
 * 2 -> 11, tori 2 -> 10. Meshes below the step are unchanged by construction. The barrier alone
 * (without the tolerances) gave 33%, and cost cones.
 */
export const LOWPOLY_STEP = 18;

const stepCache = new WeakMap();

/** A mesh's step angle in degrees, computed once per adjacency map. */
export function meshStepAngle(adjacency) {
  if (stepCache.has(adjacency)) return stepCache.get(adjacency);
  const angles = [];
  for (const [a, edges] of adjacency) {
    for (const e of edges) if (e.neighbor > a && e.angle >= 1 && e.angle < 60) angles.push(e.angle);
  }
  angles.sort((p, q) => p - q);
  const step = angles.length ? angles[angles.length >> 1] : 0;
  stepCache.set(adjacency, step);
  return step;
}

/** The crease table for a mesh: CREASE_BARRIER, with curved types widened on low-poly meshes. */
export function creaseTableFor(adjacency) {
  const step = meshStepAngle(adjacency);
  if (step < LOWPOLY_STEP) return CREASE_BARRIER;
  const curved = Math.min(80, Math.max(30, 2 * step));
  return { plane: CREASE_BARRIER.plane, cylinder: curved, cone: curved, sphere: curved,
           torus: Math.min(80, Math.max(45, 2 * step)) };
}

/** Growth tolerances for a low-poly mesh, or {} for regionGrow's defaults. */
export function lowPolyDefaults(adjacency) {
  const step = meshStepAngle(adjacency);
  return step < LOWPOLY_STEP ? {} : { angleTol: Math.max(15, 1.5 * step), tolScale: 0.75 };
}

/**
 * The dihedral angle, in degrees, at which growth for `type` treats an edge as a wall.
 * `crease` is a number for every type, a { type: degrees } table, or null for no wall.
 */
export function creaseFor(crease, type) {
  if (typeof crease === 'number') return crease;
  return crease?.[type] ?? Infinity;
}

/**
 * The exactness bar, x the part diagonal: a fit whose every vertex is this close is the group's own
 * surface at the mesh's precision (float32 coordinates quantise at ~6e-8 of their size).
 */
export const EXACT_TYPE_BAR = 1e-6;

const diagonals = new WeakMap();
/** The diagonal of the part's bounding box, cached per facets object. */
export function partDiagonal(facets) {
  if (!diagonals.has(facets)) {
    const P = facets.positions;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < P.length; i += 3) for (let k = 0; k < 3; k++) {
      if (P[i + k] < lo[k]) lo[k] = P[i + k];
      if (P[i + k] > hi[k]) hi[k] = P[i + k];
    }
    diagonals.set(facets, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]));
  }
  return diagonals.get(facets);
}

/** Degrees of freedom of the curved primitives. */
const CURVED_DOF = { cylinder: 5, cone: 6, sphere: 4, torus: 7 };


/**
 * SURFACE CROSSING: a crease inside a curved face is a coarse tessellation, not a boundary. A
 * tessellator puts every vertex ON the face's surface, so where the two triangles of a crease edge
 * have all six vertices on the fill's fitted surface (within EXACT_TYPE_BAR x the part diagonal),
 * they are the same surface whatever the dihedral between them, and growth may cross. A real face
 * boundary has at least one vertex off the surface unless the neighbouring face is the same surface.
 *
 * The fit is evidence only when it is exact on MORE distinct vertices of `region` than the type has
 * degrees of freedom: with no more vertices than parameters any surface passes through them. That is
 * looser than typeFinalGroup's 3 x, which decides between types (a low-poly cylinder's 7-10 vertices
 * also lie on a torus); here the type is chosen, and the question is only whether two triangles lie on
 * one surface. A starved half-cylinder of five strips has 12 vertices, under 3 x 5.
 * Nor is it evidence when the exact vertices are coplanar (within the same bar): two rulings of a
 * cylinder sliver, or the circle where a fillet meets a flat, lie on every cylinder or torus through
 * them AND on a plane, so they fix no curved surface (uniform Onshape: a sliver typed cylinder through
 * its two rulings spilled 45 -> 298 facets onto the tangent plane; Plasticity: a flat typed torus).
 * With paintWith's typing of starved pieces, on the CAD-style fill test (test/growEval.mjs
 * studio:model+r, onshape_eval_cad) SolidCraft clean fills 71.4 -> 75.2%, uniform Onshape 83.9 -> 84.9%,
 * OCCT 93.2 -> 93.4%; on the four-mesher set (fill_eval) game-style meshes 50.3 -> 59.2%, OCCT, NURBS
 * and gmsh within one fill. Requiring 3 x the vertices instead cost SolidCraft 1.4 points.
 * Without that evidence, or for planes (a plane face has no dihedral inside it), there is no crossing: null.
 *
 * @returns {((t: number, nb: number) => boolean)|null}
 */
export function surfaceCross(type, params, facets, region, { bar = EXACT_TYPE_BAR } = {}) {
  const dof = CURVED_DOF[type];
  if (!dof || !params) return null;
  const ev = surfaceEval(type, params);
  if (!ev) return null;
  const tol = bar * partDiagonal(facets);
  const P = facets.positions;
  const memo = new Map();
  const on = (t) => {
    let v = memo.get(t);
    if (v === undefined) {
      v = true;
      for (let k = 0; k < 3 && v; k++) {
        const o = t * 9 + k * 3;
        if (!(Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])) <= tol)) v = false;
      }
      memo.set(t, v);
    }
    return v;
  };
  const exact = new Map();   // distinct exact vertices -> offset in positions
  const crosses = (a, b) => on(a) && on(b);
  let check = dof + 1;
  for (const t of region) {
    if (!on(t)) continue;
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      exact.set(P[o] + '_' + P[o + 1] + '_' + P[o + 2], o);
    }
    if (exact.size >= check) {
      if (!coplanar(exact, P, tol)) return crosses;
      check = 2 * exact.size;
    }
  }
  return exact.size > dof && !coplanar(exact, P, tol) ? crosses : null;
}

/**
 * HELD-OUT EVIDENCE: whether a `type` surface fitted to `from` alone passes within EXACT_TYPE_BAR x the part
 * diagonal through every vertex of `to` that `from` does not have (and there is at least one). A fit exact on
 * the very vertices it was fitted to proves nothing when they leave it no freedom: a cylinder passes exactly
 * through ANY three parallel edges (a box corner), or through two rulings and one stray vertex. Predicting
 * vertices the fit never saw does; the vertices `to` shares with `from` were seen.
 */
export function surfacePredicts(type, from, to, facets, { bar = EXACT_TYPE_BAR } = {}) {
  if (!CURVED_DOF[type] || !from.size || !to.size) return false;
  const P = facets.positions;
  const key = (o) => P[o] + '_' + P[o + 1] + '_' + P[o + 2];
  const seen = new Set();
  for (const t of from) for (let k = 0; k < 3; k++) seen.add(key(t * 9 + k * 3));
  const unseen = [];
  for (const t of to) {
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      if (!seen.has(key(o))) unseen.push(o);
    }
  }
  if (!unseen.length) return false;
  const fit = fitRegionAs(type, from, facets);
  if (fit.degenerate || !fit.params) return false;
  const ev = surfaceEval(type, fit.params);
  if (!ev) return false;
  const tol = bar * partDiagonal(facets);
  return unseen.every((o) => Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])) <= tol);
}

/** Whether the points (offsets into `P`) lie within `tol` of their least-squares plane. */
function coplanar(points, P, tol) {
  let cx = 0, cy = 0, cz = 0;
  for (const o of points.values()) { cx += P[o]; cy += P[o + 1]; cz += P[o + 2]; }
  const n = points.size;
  cx /= n; cy /= n; cz /= n;
  let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (const o of points.values()) {
    const dx = P[o] - cx, dy = P[o + 1] - cy, dz = P[o + 2] - cz;
    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz; c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
  }
  const normal = eigen3([c00, c01, c02, c11, c12, c22]).vectors[0];
  for (const o of points.values()) {
    if (Math.abs((P[o] - cx) * normal[0] + (P[o + 1] - cy) * normal[1] + (P[o + 2] - cz) * normal[2]) > tol) return false;
  }
  return true;
}

/** An edge growth may not cross: a crease that `cross` does not open, or a wall. */
const blocked = (t, e, creaseDeg, wall, cross) =>
  (e.angle >= creaseDeg && !(cross && cross(t, e.neighbor))) || !!(wall && wall(t, e));

/**
 * The triangles of `allowed` reachable from `seed` without crossing an edge whose dihedral is
 * at or above `creaseDeg` (unless `cross`, a surfaceCross predicate, opens it). The seed itself is
 * always included. With no barrier (Infinity) nothing is cut.
 */
export function creaseComponent(seed, allowed, adjacency, creaseDeg, wall = null, cross = null) {
  const out = new Set([seed]);
  if (!Number.isFinite(creaseDeg) && !wall) {
    for (const t of allowed) out.add(t);
    return out;
  }
  const stack = [seed];
  while (stack.length) {
    const t = stack.pop();
    for (const e of adjacency.get(t) || []) {
      if (out.has(e.neighbor) || !allowed.has(e.neighbor) || blocked(t, e, creaseDeg, wall, cross)) continue;
      out.add(e.neighbor);
      stack.push(e.neighbor);
    }
  }
  return out;
}

/**
 * A fill's first region: the crease component of `pool` around the seed, widened across creases
 * inside one curved surface (surfaceCross). The crossing surface comes from the component's own fit
 * when that is exact; otherwise from a fit of the whole pool, because a starved curved face (a hole
 * of a few facets per turn, each step a crease) leaves a component of one strip, which no curved
 * surface can be fitted to. Returns { region, fit }.
 */
export function crossingSeed(seedTri, pool, type, facets, adjacency, creaseDeg, wall = null) {
  let region = creaseComponent(seedTri, pool, adjacency, creaseDeg, wall);
  let fit = fitRegionAs(type, region, facets);
  if (!CURVED_DOF[type] || !Number.isFinite(creaseDeg) || region.size >= pool.size) return { region, fit };
  const ok = (f) => f && !f.degenerate && f.params;
  let cross = ok(fit) ? surfaceCross(type, fit.params, facets, region) : null;
  if (!cross) {
    const whole = fitRegionAs(type, pool, facets);
    cross = ok(whole) ? surfaceCross(type, whole.params, facets, pool) : null;
  }
  if (!cross) return { region, fit };
  const wider = creaseComponent(seedTri, pool, adjacency, creaseDeg, wall, cross);
  if (wider.size <= region.size) return { region, fit };
  const refit = fitRegionAs(type, wider, facets);
  return ok(refit) ? { region: wider, fit: refit } : { region, fit };
}

const facetSizeCache = new WeakMap();

/**
 * Median edge length, used to scale the distance tolerance to the mesh. Cached per facets object:
 * it sorted every facet on every paintFrom call, 11% of auto-paint's time on a 56k-triangle mesh.
 */
function medianFacetSize(facets) {
  if (!facetSizeCache.has(facets)) facetSizeCache.set(facets, computeMedianFacetSize(facets));
  return facetSizeCache.get(facets);
}

function computeMedianFacetSize(facets) {
  const s = [];
  for (let t = 0; t < facets.count; t++) s.push(Math.sqrt(Math.max(facets.areas[t], 0)));
  s.sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] || 1;
}

/**
 * Segment a mesh into analytic primitives by RANSAC-style region growing.
 *
 * @param {object} facets     from meshCore.buildFacets
 * @param {Map} adjacency     from meshCore.buildAdjacency
 * @param {object} [opts]
 * @param {number} [opts.tolScale=1.5]   distance tolerance, in median facet sizes
 * @param {number} [opts.angleTol=25]    max facet-to-surface normal deviation, degrees
 * @param {number} [opts.minRegion=6]    smallest region to accept as a primitive
 * @param {number} [opts.seedSize=16]    facets in a proposal neighbourhood
 * @param {number} [opts.supportSlack=0.9] keep the simplest type within this
 *        fraction of the best support
 * @returns {Array<{region:Set<number>, type:string, params:object, relResidual:number}>}
 */
export function growPrimitives(facets, adjacency, opts = {}) {
  const tolScale = opts.tolScale ?? 1.5;
  const angleTol = opts.angleTol ?? 25;
  const minRegion = opts.minRegion ?? 6;
  const seedSize = opts.seedSize ?? 16;
  const supportSlack = opts.supportSlack ?? 0.9;

  const tolD = tolScale * medianFacetSize(facets);
  const cosTolA = Math.cos(angleTol * Math.PI / 180);

  const taken = new Uint8Array(facets.count);
  const accepted = [];

  // Largest facets first: they carry the most evidence and belong to the
  // biggest faces, which we want to claim before slivers fragment them.
  const order = [...Array(facets.count).keys()]
    .sort((a, b) => facets.areas[b] - facets.areas[a]);

  // Single greedy pass. Re-proposing every seed on every round is O(n x rounds)
  // and far too slow to run in a browser; seeding from the largest untaken facet
  // and committing immediately is O(n) proposals, and the refit-and-regrow step
  // below recovers most of what the exhaustive search would have found.
  for (const seed of order) {
    if (taken[seed]) continue;

    const nb = neighbourhood(seed, adjacency, taken, seedSize);
    if (nb.size < 4) continue;

    const candidates = [];
    for (const type of TYPES) {
      const fit = fitRegionAs(type, nb, facets);
      if (fit.degenerate || !fit.params) continue;
      if (!(fit.relResidual < 0.05)) continue;

      const region = growOn(nb, facets, adjacency, type, fit.params, tolD, cosTolA, taken);
      if (region.size < minRegion) continue;

      // Refit on the full support, then regrow — the seed patch is a poor
      // estimate of a large face, and a better surface claims more of it.
      const refit = fitRegionAs(type, region, facets);
      let final = region, fParams = fit.params, fRes = fit.relResidual;
      if (!refit.degenerate && refit.params) {
        const grown = growOn(region, facets, adjacency, type, refit.params,
                             tolD, cosTolA, taken);
        if (grown.size >= region.size) final = grown;
        fParams = refit.params;
        fRes = refit.relResidual;
      }
      candidates.push({ region: final, type, params: fParams, relResidual: fRes });
    }

    // Parsimony: a more general primitive always fits at least as well and will
    // happily grow across a boundary, so prefer the SIMPLEST type whose support
    // is within `supportSlack` of the best. Choosing purely by region size makes
    // cylinders absorb planes and produces far more of them than the part has.
    let best = null;
    if (candidates.length) {
      const maxSize = Math.max(...candidates.map(c => c.region.size));
      const viable = candidates
        .filter(c => c.region.size >= supportSlack * maxSize)
        .sort((a, b) => TYPES.indexOf(a.type) - TYPES.indexOf(b.type)
                     || b.region.size - a.region.size);
      best = viable[0] ?? null;
    }

    if (!best) continue;
    for (const t of best.region) taken[t] = 1;
    accepted.push(best);
  }

  // Whatever is left over, grouped into connected components, is freeform.
  const leftovers = [];
  for (let t = 0; t < facets.count; t++) {
    if (taken[t]) continue;
    const comp = new Set([t]);
    const q = [t];
    taken[t] = 1;
    while (q.length) {
      const c = q.pop();
      for (const e of adjacency.get(c) || []) {
        if (taken[e.neighbor]) continue;
        taken[e.neighbor] = 1;
        comp.add(e.neighbor);
        q.push(e.neighbor);
      }
    }
    leftovers.push({ region: comp, type: 'nurbs', params: null, relResidual: Infinity });
  }

  return accepted.concat(leftovers);
}

// ── Interactive painting ─────────────────────────────────────────────────────

/**
 * Bucket-fill from a clicked triangle, bounded by SURFACE FIT rather than by
 * crease angle.
 *
 * Crease-angle fill asks whether a triangle's neighbour is parallel to it, which
 * is the wrong question at a tangent junction: a cone running into a tangent
 * planar face has ~0 dihedral angle at the boundary, so the fill spills across
 * no matter how tight the threshold. Asking instead whether each triangle lies
 * on the surface BEING PAINTED stops the fill exactly at the junction, because
 * the planar face's facets are not on the cone.
 *
 * This is the same growth used by growPrimitives(), but with the two things that
 * make automatic segmentation hard supplied by the user: which primitive, and
 * where to start.
 *
 * @param {number} seedTri   triangle index under the cursor
 * @param {string} type      'plane' | 'cylinder' | 'cone' | 'sphere' | 'torus'
 * @param {object} facets    from meshCore.buildFacets
 * @param {Map} adjacency    from meshCore.buildAdjacency
 * @param {object} [opts]
 * @param {number} [opts.tolScale=0.5]  distance tolerance, in median facet sizes
 * @param {number} [opts.angleTol=15]   max facet-to-surface normal deviation, deg
 * @param {number} [opts.seedSize=12]   facets used for the first fit
 * @param {number} [opts.iterations=4]  grow/refit rounds
 * @param {Set<number>} [opts.seedRegion]  paint from an existing selection
 *        instead of a single triangle (shift-click to extend)
 * @returns {{region:Set<number>, type:string, params:object|null,
 *           relResidual:number, degenerate?:boolean, reason?:string}}
 *
 * STATUS (test/paint.mjs): works where crease fill cannot, fails where the face
 * is small relative to its neighbours.
 *
 *   tangent-fillet, which crease fill merges into one 4512-triangle blob
 *   spanning three faces:
 *     paint PLANE on the base ....... purity 100%, recall 100%
 *     paint CYLINDER on the wall .... purity  75%, recall 100%, r=19.986 (true 20)
 *     paint PLANE on the top ........ purity 100%, recall 100%  (73% before CREASE_BARRIER)
 *   The cylinder's ~25% over-reach is the tangent blend: near the junction the
 *   fillet really is inside tolerance of the cylinder, and a tangent junction
 *   has no crease for the barrier to stop at. Tightening tolScale trades that
 *   purity back against recall.
 *
 *   WatchStandMedium conical faces .. 3/4 with CREASE_BARRIER (was 1/4): the
 *   59 and 45 deg cones now come back to 0.04 deg. The failure before was the
 *   seed patch: neighbourhood() was a plain adjacency BFS, so on a face small
 *   next to its neighbours it crossed the boundary and poisoned the first fit.
 *   The seed patch is now crease-bounded, and so is growth. The remaining miss
 *   is a 9.85 deg cone whose 12-triangle seed recovers only 3.7 deg.
 *
 * Crease angle is still the wrong tool at a TANGENT boundary (no crease), so it
 * is a wall added to the surface test, never a replacement for it.
 */
export function paintFrom(seedTri, type, facets, adjacency, opts = {}) {
  // Low-poly meshes (median step angle >= LOWPOLY_STEP) get a wider barrier and tolerances by default.
  const lowPoly = lowPolyDefaults(adjacency);
  const tolD = (opts.tolScale ?? lowPoly.tolScale ?? 0.5) * medianFacetSize(facets);
  const cosTolA = Math.cos((opts.angleTol ?? lowPoly.angleTol ?? 15) * Math.PI / 180);
  const iterations = opts.iterations ?? 4;
  const creaseDeg = creaseFor(opts.crease === undefined ? creaseTableFor(adjacency) : opts.crease, type);
  // A wall predicate (t, edge) => boolean stops growth at an edge whatever the fit says. Callers may
  // pass their own (js/edgeWall.js: the learned face-boundary scorer); otherwise it is the
  // curvature-jump wall, off unless opts.tangent asks for it.
  const given = opts.wall && (!opts.wall.types || opts.wall.types.includes(type)) ? opts.wall : null;
  const wall = given ?? tangentWall(facets, type, opts.tangent === undefined ? TANGENT_BARRIER : opts.tangent);
  // opts.taken: facets already painted into another group, which growth never enters.
  const none = opts.taken ?? new Uint8Array(facets.count);

  // A supplied region (a model's proposal) is cut back to the part the click can reach without
  // crossing a crease, or a proposal spanning a bend would carry the fill over it.
  // Taken facets come out BEFORE the component is found: a component found through them and then
  // cut would leave pieces joined only across another group, and growth would paint both.
  // A crease inside one curved surface is crossed (surfaceCross, crossingSeed).
  // The wall (the learned boundary) is NOT a cut here, only in growth. It has false walls inside faces
  // that growth does not get around; growth starts from every proposal facet that fits, so a proposal
  // spanning a false wall joins both sides, which a cut here would forbid. On the 150 meshes with the most
  // cut cylinders (lab doritos, auto paint as studioExport runs it), true cylinders kept whole: SolidCraft
  // 72.7 -> 73.6%, native OCCT 69.4 -> 78.1%, Plasticity 52.7 -> 60.2% (cylinders taken into another group
  // up 1-3 points, mostly small ones into torus fills); other types within a point. Measured the same or
  // worse: cutting only where the facet beyond is off a fit of the click's side or of the whole proposal;
  // fitting the whole proposal but growing from the click's side only (planes found once +2-4 points,
  // cylinders back where they were).
  let region, fit;
  if (opts.seedRegion && opts.seedRegion.size) {
    const allowed = opts.taken ? new Set([...opts.seedRegion].filter((t) => !opts.taken[t])) : opts.seedRegion;
    ({ region, fit } = crossingSeed(seedTri, allowed, type, facets, adjacency, creaseDeg));
  } else {
    region = neighbourhood(seedTri, adjacency, none, opts.seedSize ?? 12, creaseDeg, wall);
    fit = fitRegionAs(type, region, facets);
    // Without a proposal, a click on a starved curved face gets a crease-bounded patch of one strip;
    // the plain neighbourhood, cut where it leaves the surface, is the alternative.
    if (CURVED_DOF[type] && (fit.degenerate || !fit.params || !surfaceCross(type, fit.params, facets, region))) {
      const plain = neighbourhood(seedTri, adjacency, none, opts.seedSize ?? 12, Infinity, wall);
      const wide = crossingSeed(seedTri, plain, type, facets, adjacency, creaseDeg, wall);
      if (wide.region.size > region.size && !wide.fit.degenerate && wide.fit.params) ({ region, fit } = wide);
    }
  }
  if (fit.degenerate || !fit.params) {
    return { region: new Set([seedTri]), type, params: null,
             relResidual: Infinity, degenerate: true, reason: fit.reason };
  }

  // A fit from a dozen triangles around the click is a poor estimate of a whole
  // face, so alternate growing and refitting until the region stops changing.
  // Each refit sees more of the surface and claims more of it in turn.
  for (let i = 0; i < iterations; i++) {
    const cross = surfaceCross(type, fit.params, facets, region);
    const grown = growOn(region, facets, adjacency, type, fit.params,
                         tolD, cosTolA, none, creaseDeg, wall, cross);
    if (grown.size === 0) break;

    const refit = fitRegionAs(type, grown, facets);
    if (refit.degenerate || !refit.params) break;

    const stable = grown.size === region.size;
    region = grown;
    fit = refit;
    if (stable) break;
  }

  return { region, type, params: fit.params, relResidual: fit.relResidual };
}
