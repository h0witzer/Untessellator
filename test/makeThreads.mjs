/**
 * makeThreads.mjs — threaded test parts with an exact B-rep truth, for test/threadScore.mjs.
 *
 * WHY. The thread pass (js/helical.js) was built on one user part with no true STEP, so nothing said how
 * close its helicoids come to the real flanks, or whether it splits or swallows true faces. These parts are
 * made by OpenCASCADE, independently of helical.js: a trapezoidal groove profile swept along an exact helix
 * (a 2D line on a cylindrical surface, BRepOffsetAPI_MakePipeShell with a fixed binormal along the axis), cut
 * from a block (internal thread) or a rod (external thread). The STEP is the truth; each mesh triangle
 * carries the id of the true face it was cut from.
 *
 * Meshers: OCCT's BRepMesh at two densities, and gmsh's Frontal-Delaunay (ml/gmsh_mesh_step.py), a different
 * algorithm with near-isotropic triangles, because a pass tuned on one mesher's pattern can fail on another's.
 * gmsh surfaces are matched to OCCT faces by centroid and area, as ml/mesher_bake.py does.
 *
 * Usage:  node test/makeThreads.mjs <out dir> [--gmsh <python with gmsh>]
 * Writes, per part and mesher: <part>-<mesher>.stl, <part>-<mesher>.fid (int32, true face per triangle);
 * per part: <part>.step and <part>.truth.json ({faces: [{id, type, area, centroid, thread}], helix: {...}}).
 */

import { writeFileSync, readFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { loadOcct, writeStep } from '../js/knit/index.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const flag = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args.splice(i, 2)[1] : d; };
const GMSH = flag('--gmsh', null);
const OUT = args[0];
if (!OUT) { console.error('usage: node test/makeThreads.mjs <out dir> [--gmsh <python>]'); process.exit(2); }
mkdirSync(OUT, { recursive: true });

/**
 * The parts: the thread's axis is z through the origin. `inside`: a threaded hole in a block (the groove cut
 * outward from the minor radius; `octagon`: the hole an octagon of that inscribed radius, whose walls the groove
 * cuts into strips, as on a Multiboard tile); else a threaded rod (the groove cut inward from the major radius).
 * Profile: a symmetric trapezoid groove of `depth`, `flank` degrees off the radial, `root` wide at its
 * bottom; the helix runs past both ends of the body, so the thread runs out at its end faces (`from`: the
 * groove starts at that height instead, ending in the rod short of the bolt's head).
 */
const PARTS = [
  { name: 'nut-m16x2',     inside: true,  major: 8,    pitch: 2,   depth: 1.08, flank: 30, root: 0.25, body: [30, 30, 12] },
  { name: 'bolt-m10x1.5',  inside: false, major: 5,    pitch: 1.5, depth: 0.81, flank: 30, root: 0.19, length: 16, from: 1.5 },
  { name: 'plate-m6x1',    inside: true,  major: 3,    pitch: 1,   depth: 0.54, flank: 30, root: 0.12, body: [16, 16, 5] },
  { name: 'tile-tr25x2.5', inside: true,  major: 12.5, pitch: 2.5, depth: 1.25, flank: 15, root: 0.6,  body: [40, 40, 6], octagon: 11.6 },
];
const MESHES = [['occt-coarse', 0.02, 0.5], ['occt-fine', 0.005, 0.25]];   // [name, linear deflection, angular (rad)]

const oc = await loadOcct();
const P = (x, y, z) => new oc.gp_Pnt_3(x, y, z);

/** The helical groove as a solid: the trapezoid swept along a helix of `turns` turns from z0. */
function groove(part, z0, turns) {
  const { inside, major, pitch, depth, flank } = part;
  const rIn = inside ? major - depth : major - depth, rOut = major;
  // the profile in the xz plane at angle 0: the groove's open side spans past the body by a margin, so the
  // boolean has no coincident faces
  const t = Math.tan(flank * Math.PI / 180), margin = 0.3;
  const half = part.root / 2;
  // inside: the groove's bottom (narrow, the root) is at rOut, its mouth at rIn; outside the other way round
  const [rBot, rMouth] = inside ? [rOut, rIn - margin] : [rIn, rOut + margin];
  const wBot = half, wMouth = half + Math.abs(rMouth - rBot) * t;
  const poly = new oc.BRepBuilderAPI_MakePolygon_1();
  for (const [r, z] of [[rBot, -wBot], [rMouth, -wMouth], [rMouth, wMouth], [rBot, wBot]]) poly.Add_1(P(r, 0, z0 + z));
  poly.Close();
  const profile = poly.Wire();
  // the spine: a helix of radius rBot, as a 2D line on the cylinder (u: angle, v: height)
  const ax = new oc.gp_Ax3_3(P(0, 0, 0), new oc.gp_Dir_4(0, 0, 1), new oc.gp_Dir_4(1, 0, 0));
  const cyl = new oc.Geom_CylindricalSurface_1(ax, rBot);
  const line = new oc.Geom2d_Line_3(new oc.gp_Pnt2d_3(0, z0), new oc.gp_Dir2d_4(2 * Math.PI, pitch));
  const L = turns * Math.hypot(2 * Math.PI, pitch);
  const edge = new oc.BRepBuilderAPI_MakeEdge_31(new oc.Handle_Geom2d_Curve_2(line), new oc.Handle_Geom_Surface_2(cyl), 0, L).Edge();
  oc.BRepLib.BuildCurves3d_2(edge);
  const spine = new oc.BRepBuilderAPI_MakeWire_2(edge).Wire();
  const pipe = new oc.BRepOffsetAPI_MakePipeShell(spine);
  pipe.SetMode_3(new oc.gp_Dir_4(0, 0, 1));   // fixed binormal: the profile stays in a plane through the axis
  pipe.Add_1(profile, false, false);
  pipe.Build(new oc.Message_ProgressRange_1());
  if (!pipe.IsDone()) throw new Error(`${part.name}: the sweep failed`);
  pipe.MakeSolid();
  // the profile's winding decides which side the sweep's solid is on: an outside thread's is the other way
  // round from an inside one's, and an inside-out solid removes nothing
  const solid = pipe.Shape();
  return volume(solid) < 0 ? solid.Reversed() : solid;
}

/** body minus `tool`, with a fuzzy value (the sweep's surfaces are approximations); the volume it removed */
function cut(body, tool, what) {
  const A = new oc.TopTools_ListOfShape_1(), T = new oc.TopTools_ListOfShape_1();
  A.Append_1(body); T.Append_1(tool);
  const c = new oc.BRepAlgoAPI_Cut_1();
  c.SetArguments(A); c.SetTools(T); c.SetFuzzyValue(1e-5);
  c.Build(new oc.Message_ProgressRange_1());
  if (!c.IsDone() || c.HasErrors()) throw new Error(`${what}: the cut failed`);
  return c.Shape();
}

function volume(shape) {
  const p = new oc.GProp_GProps_1();
  oc.BRepGProp.VolumeProperties_1(shape, p, false, false, false);
  return p.Mass();
}

function build(part) {
  const { inside, major, pitch, depth } = part;
  let body, h;
  if (inside) {
    const [w, d, hh] = part.body; h = hh;
    body = new oc.BRepPrimAPI_MakeBox_4(P(-w / 2, -d / 2, 0), P(w / 2, d / 2, h)).Shape();
    let hole;
    if (part.octagon) {
      // an octagonal hole, its walls inside the thread's major radius: the groove cuts each wall into strips
      const poly = new oc.BRepBuilderAPI_MakePolygon_1();
      const R = part.octagon / Math.cos(Math.PI / 8);
      for (let k = 0; k < 8; k++) { const a = Math.PI / 8 + k * Math.PI / 4; poly.Add_1(P(R * Math.cos(a), R * Math.sin(a), -1)); }
      poly.Close();
      const face = new oc.BRepBuilderAPI_MakeFace_15(poly.Wire(), true).Face();
      hole = new oc.BRepPrimAPI_MakePrism_1(face, new oc.gp_Vec_4(0, 0, h + 2), false, true).Shape();
    } else {
      hole = new oc.BRepPrimAPI_MakeCylinder_3(new oc.gp_Ax2_3(P(0, 0, -1), new oc.gp_Dir_4(0, 0, 1)), major - depth, h + 2).Shape();
    }
    body = cut(body, hole, `${part.name} hole`);
  } else {
    h = part.length;
    body = new oc.BRepPrimAPI_MakeCylinder_3(new oc.gp_Ax2_3(P(0, 0, 0), new oc.gp_Dir_4(0, 0, 1)), major, h).Shape();
    // a head, so the part is not one revolved blank
    const head = new oc.BRepPrimAPI_MakeBox_4(P(-major * 1.6, -major * 1.6, -4), P(major * 1.6, major * 1.6, 0)).Shape();
    body = new oc.BRepAlgoAPI_Fuse_3(body, head, new oc.Message_ProgressRange_1()).Shape();
  }
  // the groove a turn at a time: OCCT's boolean silently drops one long sweep (8 turns or more, or one running
  // out through an end face: the result kept the body's volume), while one-turn pieces cut cleanly, every full
  // turn removing the same volume
  const z0 = part.from ?? -2 * pitch, turns = Math.ceil((h - z0) / pitch) + 2;
  const removed = [];
  for (let k = 0; k < turns; k++) {
    const before = volume(body);
    body = cut(body, groove(part, z0 + k * pitch, 1), `${part.name} turn ${k}`);
    removed.push(before - volume(body));
  }
  // the turns wholly inside the body all remove one volume; a piece the boolean dropped would remove none
  const full = removed.filter((v, k) => (z0 + k * pitch) > pitch && (z0 + (k + 1) * pitch) < h - pitch);
  if (full.length && Math.max(...full) - Math.min(...full) > 1e-3 * Math.max(...full)) throw new Error(`${part.name}: turns removed ${full.join(', ')}`);
  return body;
}

const TYPES = ['plane', 'cylinder', 'cone', 'sphere', 'torus', 'bezier', 'bspline', 'revolution', 'extrusion', 'offset', 'other'];

function facesOf(shape) {
  const out = [];
  const ex = new oc.TopExp_Explorer_2(shape, oc.TopAbs_ShapeEnum.TopAbs_FACE, oc.TopAbs_ShapeEnum.TopAbs_SHAPE);
  for (; ex.More(); ex.Next()) out.push(oc.TopoDS.Face_1(ex.Current()));
  return out;
}

function faceInfo(face, id) {
  const ad = new oc.BRepAdaptor_Surface_2(face, true);
  const type = TYPES[ad.GetType().value] ?? 'other';
  const props = new oc.GProp_GProps_1();
  oc.BRepGProp.SurfaceProperties_1(face, props, false, false);
  const c = props.CentreOfMass();
  return { id, type, area: props.Mass(), centroid: [c.X(), c.Y(), c.Z()] };
}

/** OCCT's triangulation of every face: positions (9 per triangle) and the face of each, wound outward. */
function occtMesh(shape, faces, lin, ang) {
  new oc.BRepMesh_IncrementalMesh_2(shape, lin, false, ang, false);
  const pos = [], fid = [];
  faces.forEach((face, id) => {
    const loc = new oc.TopLoc_Location_1();
    const tri = oc.BRep_Tool.Triangulation(face, loc, 0);
    if (tri.IsNull()) throw new Error(`face ${id} has no triangulation`);
    const T = tri.get(), tr = loc.Transformation();
    const rev = face.Orientation_1() === oc.TopAbs_Orientation.TopAbs_REVERSED;
    for (let i = 1; i <= T.NbTriangles(); i++) {
      const t = T.Triangle(i);
      let k = [t.Value(1), t.Value(2), t.Value(3)];
      if (rev) k = [k[0], k[2], k[1]];
      for (const n of k) { const p = T.Node(n).Transformed(tr); pos.push(p.X(), p.Y(), p.Z()); }
      fid.push(id);
    }
  });
  return { pos: Float32Array.from(pos), fid: Int32Array.from(fid) };
}

/**
 * Each face's surface id: faces on one surface share it (a flank the turn-by-turn cut split into pieces; wall
 * strips the groove cut apart; the crest cylinder's pieces). Planes by normal and offset, cylinders by axis and
 * radius (from the face's own geometry), a sweep face by the profile edge its vertices lie on, unscrewed: at
 * angle phi a vertex at height z sits on the profile at z - pitch phi / 2 pi, modulo the pitch.
 */
function surfaceIds(part, faces, info, mesh) {
  const key = new Map(), r6 = (v) => (Math.round(v * 1e5) / 1e5 + 0).toFixed(5);
  const verts = new Map();
  for (let t = 0; t < mesh.fid.length; t++) (verts.get(mesh.fid[t]) ?? verts.set(mesh.fid[t], []).get(mesh.fid[t])).push(t);
  const { inside, major, pitch, depth, flank } = part, tf = Math.tan(flank * Math.PI / 180);
  // the groove's profile in (r, s), as groove() draws it: its bottom at rBot, its flanks opening toward rMouth
  const rBot = inside ? major : major - depth, rMouth = inside ? major - depth - 0.3 : major + 0.3;
  const wBot = part.root / 2, wMouth = wBot + Math.abs(rMouth - rBot) * tf;
  const lines = { 'flank-': [[rBot, -wBot], [rMouth, -wMouth]], 'flank+': [[rBot, wBot], [rMouth, wMouth]], root: [[rBot, -wBot], [rBot, wBot]] };
  const off = ([[r1, s1], [r2, s2]], r, sv) => Math.abs((r2 - r1) * (s1 - sv) - (r1 - r) * (s2 - s1)) / Math.hypot(r2 - r1, s2 - s1);
  faces.forEach((face, i) => {
    const f = info[i];
    const ad = new oc.BRepAdaptor_Surface_2(face, true);
    let k;
    if (f.type === 'plane') {
      const ax = ad.Plane().Axis(), d = ax.Direction(), o = ax.Location();
      k = `plane ${r6(d.X())} ${r6(d.Y())} ${r6(d.Z())} ${r6(d.X() * o.X() + d.Y() * o.Y() + d.Z() * o.Z())}`;
    } else if (f.type === 'cylinder') {
      const c = ad.Cylinder(), d = c.Axis().Direction(), o = c.Axis().Location();
      const s0 = d.X() * o.X() + d.Y() * o.Y() + d.Z() * o.Z(), foot = [o.X() - s0 * d.X(), o.Y() - s0 * d.Y(), o.Z() - s0 * d.Z()];
      k = `cylinder ${[d.X(), d.Y(), d.Z()].map((v) => r6(Math.abs(v))).join(' ')} ${foot.map(r6).join(' ')} ${r6(c.Radius())}`;
    } else {
      // the profile edge nearest every vertex of the face, on average
      const z0 = part.from ?? -2 * pitch, err = Object.fromEntries(Object.keys(lines).map((n) => [n, 0]));
      let n = 0;
      for (const t of verts.get(i) ?? []) for (let a = 0; a < 3; a++) {
        const x = mesh.pos[t * 9 + a * 3], y = mesh.pos[t * 9 + a * 3 + 1], z = mesh.pos[t * 9 + a * 3 + 2];
        const r = Math.hypot(x, y), phi = Math.atan2(y, x);
        let sv = (z - z0 - pitch * phi / (2 * Math.PI)) % pitch;
        if (sv < -pitch / 2) sv += pitch; if (sv >= pitch / 2) sv -= pitch;
        for (const [name, seg] of Object.entries(lines)) err[name] += off(seg, r, sv);
        n++;
      }
      const [best, e] = Object.entries(err).sort((p, q) => p[1] - q[1])[0];
      f.profileError = e / Math.max(1, n);
      k = `sweep ${best}`;
    }
    if (!key.has(k)) key.set(k, key.size);
    f.surface = key.get(k);
    f.surfaceKey = k;
  });
}

function writeStl(path, pos) {
  const n = pos.length / 9, buf = Buffer.alloc(84 + 50 * n);
  buf.writeUInt32LE(n, 80);
  for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) buf.writeFloatLE(pos[t * 9 + k], 84 + 50 * t + 12 + 4 * k);
  writeFileSync(path, buf);
}

for (const part of PARTS) {
  const shape = build(part);
  const check = new oc.BRepCheck_Analyzer(shape, true, false);
  if (!check.IsValid_2()) throw new Error(`${part.name}: the built solid is not valid`);
  const faces = facesOf(shape);
  const info = faces.map(faceInfo);
  // a thread face: one the sweep made (none of the block's, hole's or rod's own analytic faces)
  for (const f of info) f.thread = !['plane', 'cylinder'].includes(f.type);
  const stepPath = join(OUT, `${part.name}.step`);
  writeFileSync(stepPath, writeStep(oc, shape));
  const counts = {};
  for (const f of info) counts[f.type] = (counts[f.type] ?? 0) + 1;
  const made = [];
  let fine = null;
  for (const [mesher, lin, ang] of MESHES) {
    const { pos, fid } = occtMesh(shape, faces, lin, ang);
    fine = { pos, fid };
    writeStl(join(OUT, `${part.name}-${mesher}.stl`), pos);
    writeFileSync(join(OUT, `${part.name}-${mesher}.fid`), Buffer.from(fid.buffer));
    made.push(`${mesher} ${fid.length}`);
  }
  if (GMSH) {
    // gmsh meshes the STEP itself; its surfaces matched to these faces by centroid and area
    const tmp = join(OUT, `${part.name}-gmsh.json`);
    execFileSync(GMSH, [join(HERE, '..', 'ml', 'gmsh_mesh_step.py'), stepPath, tmp], { stdio: ['ignore', 'ignore', 'inherit'] });
    const g = JSON.parse(readFileSync(tmp, 'utf8'));
    const diag = Math.hypot(...(part.body ?? [part.major * 3.2, part.major * 3.2, part.length + 4]));
    const match = new Map();
    for (const s of g.surfaces) {
      let best = -1, bd = Infinity;
      info.forEach((f, i) => {
        const d = Math.hypot(...f.centroid.map((v, k) => v - s.centroid[k])) / diag + Math.abs(f.area - s.area) / Math.max(f.area, 1e-9);
        if (d < bd) { bd = d; best = i; }
      });
      if (bd > 1e-3) throw new Error(`${part.name}: gmsh surface ${s.tag} matches no face (${bd.toExponential(1)})`);
      match.set(s.tag, best);
    }
    const fid = Int32Array.from(g.tags, (tag) => match.get(tag));
    // gmsh's winding is its own: each triangle is turned to face as the nearest triangle of the same face in
    // OCCT's fine mesh does, which is wound outward
    const ref = fine, pos = Float32Array.from(g.positions);
    const cen = (Q, t) => [0, 1, 2].map((a) => (Q[t * 9 + a] + Q[t * 9 + 3 + a] + Q[t * 9 + 6 + a]) / 3);
    const nrm = (Q, t) => { const e = [0, 1, 2].map((a) => Q[t * 9 + 3 + a] - Q[t * 9 + a]), f = [0, 1, 2].map((a) => Q[t * 9 + 6 + a] - Q[t * 9 + a]);
      return [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]; };
    const byFace = new Map();
    for (let t = 0; t < ref.fid.length; t++) (byFace.get(ref.fid[t]) ?? byFace.set(ref.fid[t], []).get(ref.fid[t])).push(t);
    let flipped = 0;
    for (let t = 0; t < fid.length; t++) {
      const c = cen(pos, t);
      let best = -1, bd = Infinity;
      for (const u of byFace.get(fid[t])) { const d = Math.hypot(...cen(ref.pos, u).map((v, a) => v - c[a])); if (d < bd) { bd = d; best = u; } }
      const n = nrm(pos, t), m = nrm(ref.pos, best);
      if (n[0] * m[0] + n[1] * m[1] + n[2] * m[2] < 0) {
        flipped++;
        for (let a = 0; a < 3; a++) [pos[t * 9 + 3 + a], pos[t * 9 + 6 + a]] = [pos[t * 9 + 6 + a], pos[t * 9 + 3 + a]];
      }
    }
    writeStl(join(OUT, `${part.name}-gmsh.stl`), pos);
    writeFileSync(join(OUT, `${part.name}-gmsh.fid`), Buffer.from(fid.buffer));
    made.push(`gmsh ${fid.length} (${flipped} turned)`);
  }
  surfaceIds(part, faces, info, fine);
  writeFileSync(join(OUT, `${part.name}.truth.json`), JSON.stringify({ part, volume: volume(shape), faces: info }, null, 1));
  console.log(`${part.name}: ${faces.length} faces (${new Set(info.map((f) => f.surface)).size} surfaces) ${JSON.stringify(counts)}, ${info.filter((f) => f.thread).length} thread faces; ${made.join(', ')} triangles`);
}
