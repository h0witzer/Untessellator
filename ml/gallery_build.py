#!/usr/bin/env python3
"""
gallery_build.py - the verified-results gallery: every part whose exported STEP matches the original CAD
(step_match.py), written as data for the static gallery site.

    python gallery_build.py          (the site is the Untessellator-Gallery checkout beside this repo)

Two corpora:

  one-shot  test/studioExport.mjs --repair output, Untessellator's Auto-paint then Export STEP with default
            settings (then Repair and Export again when that isn't every face analytic) and no hand edits,
            for the meshes in --oneshot-in. A part whose report has "crashed" (the export died) counts as
            'no export'. The original of a part named <model>_<idx> is
            <originals>/<model>/<model>_<hash>_step_<idx>.step (ABC's layout).
  painted   --painted <dir>/<name>/ holds:
              export.step     Untessellator's Export STEP
              original.step   the CAD the mesh came from
              report.zip      Untessellator's report (the flag button): its groups say which ones were painted by
                              hand, and its part.stl is the input if it has the mesh
              <name>.stl      the mesh (input.stl in older folders), if report.zip has none
              meta.json       optional: {"title", "credit", "link", "license"}
            The queue's folders are one-shot misses (--queue-order, --queue-add). --collect [<downloads>] first moves
            Untessellator's downloads into them: <name>.stp (Untessellator names it after the mesh) as export.step,
            and each Untessellator-report-*.zip as the report.zip of the part whose mesh has its triangle count.
            A one-shot miss whose <id>.stp is in the downloads gets a folder first, so a part opened from its
            gallery page ("Open in Untessellator") and exported is collected with no queue step.

Writes into the site:
  data/gallery.json       the criteria, a tally per corpus, one row per matching part and one per one-shot miss
                          (corpus "missed", the "Not matched yet" tab)
  data/results.csv        every one-shot part's verdict, in corpus_score.py's columns
  parts/<id>/view.bin     a match: our STEP's faces (triangulated per face) and edges, for the viewer.
                          A miss: the original's
  parts/<id>/view-ours.bin  a miss: our STEP, when it has at most OURS_VIEW_FACES (not a facet fallback)
  parts/<id>/<id>.zip     a match: input.stl, export.step, original.step, match.json.
                          A miss: original.step, labels.json, match.json, and export.step when it is viewable
  parts/<id>/<id>.stl     a miss: the input, which the page opens in Untessellator (?mesh=) for painting
  parts/<id>/thumb.png    drawn by the site's own viewer in headless Chrome (--no-thumbs skips)

--corpus also writes <work>/corpus/untessellator-<name>.zip, the test corpus the site links to as a release
download: stl/<id>.stl, original/<id>.step, labels/<id>.json (the original face of every triangle), the
one-shot results as results-<commit>.csv and a README. Upload it to the gallery repo's release <name>.

and into --work:
  match/<id>.json         step_match's report per part, reused while neither STEP changes
  misses.json             the one-shot parts that did not match, closest first: the queue for painting by hand
  painted/QUEUE.md        the painting queue, the parts still to paint first: what each one-shot got wrong, how
                          each painted export did, and the steps
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_score import COLUMNS, reason_key, row as result_row  # noqa: E402

GALLERY_REPO = 'h0witzer/Untessellator-Gallery'
ABC_TYPES = ['Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus', 'Revolution', 'Extrusion', 'BSpline', 'Other']


def ours_viewable(rep):
    """A miss's export gets a view and goes in its zip unless it is a facet fallback (far more faces than the
    original: thousands of flat triangles, tens of MB of STEP)."""
    t, o = (rep or {}).get('truth') or {}, (rep or {}).get('ours') or {}
    return bool(o.get('faces')) and o['faces'] <= 3 * (t.get('faces') or 0) + 50

KINDS =['plane', 'cylinder', 'cone', 'sphere', 'torus', 'bspline', 'revolution', 'extrusion', 'other']
CHROME = [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
          Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')]


# ---------------------------------------------------------------------------------------------- matching

def run_match(job, tol, work):
    """step_match on one (id, ours, original), cached in <work>/match/<id>.json."""
    from step_match import VERSION, match
    pid, ours, original = job
    cache = work / 'match' / f'{pid}.json'
    newest = max(Path(ours).stat().st_mtime, Path(original).stat().st_mtime)
    if cache.exists() and cache.stat().st_mtime > newest:
        rep = json.loads(cache.read_text())
        if rep.get('tol_mm') == tol and rep.get('version') == VERSION:
            return pid, rep
    try:
        rep = match(ours, original, tol)
    except Exception as e:                                  # an OCCT failure is a non-match, not a crash
        rep = {'match': False, 'reason': f'verifier error: {e}'}
    cache.write_text(json.dumps(rep))
    return pid, rep


# ---------------------------------------------------------------------------------------------- view.bin

def view_bin(step_path, path, pairs=()):
    """Our STEP for the viewer: 'SGV1', uint32 header length, JSON header (space-padded to 4 bytes), then
    float32 positions, uint32 triangle indices and float32 edge segments (two points each). Each face has
    its own vertices, so normals are smooth within a face and sharp across edges. Seam edges are left out.
    `pairs` (step_match's per-face rows) give the header's `info`: per face of ours, [distance to its
    partner in mm, the partner's size parameters]."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from step_match import KIND, read_step, shape_map
    from OCP.GeomAdaptor import GeomAdaptor_Surface
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    shape = read_step(step_path)
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    diag = math.dist((x0, y0, z0), (x1, y1, z1))
    BRepMesh_IncrementalMesh(shape, 1e-3 * diag, False, 0.2, True)

    pos, idx, faces = [], [], []
    nv = nt = 0
    for f in shape_map(shape, TopAbs_FACE):
        f = TopoDS.Face_s(f)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        kind = KIND.get(GeomAdaptor_Surface(BRep_Tool.Surface_s(f)).GetType(), 'other')
        if tri is None:
            faces.append([KINDS.index(kind), nv, 0, nt, 0])
            continue
        tr = loc.Transformation()
        p = np.array([[q.X(), q.Y(), q.Z()] for q in
                      (tri.Node(i).Transformed(tr) for i in range(1, tri.NbNodes() + 1))])
        t = np.array([[tri.Triangle(i).Value(k) for k in (1, 2, 3)] for i in range(1, tri.NbTriangles() + 1)]) - 1
        if f.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        faces.append([KINDS.index(kind), nv, len(p), nt, len(t)])
        pos.append(p)
        idx.append(t + nv)
        nv += len(p)
        nt += len(t)

    segs = []
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        if BRep_Tool.Degenerated_s(e) or m.FindFromIndex(i).Extent() == 0:
            continue
        f = TopoDS.Face_s(m.FindFromIndex(i).First())
        if BRep_Tool.IsClosed_s(e, f):
            continue
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        poly = BRep_Tool.PolygonOnTriangulation_s(e, tri, loc) if tri is not None else None
        if poly is None:
            continue
        tr = loc.Transformation()
        q = [tri.Node(poly.Node(k)).Transformed(tr) for k in range(1, poly.NbNodes() + 1)]
        q = np.array([[a.X(), a.Y(), a.Z()] for a in q])
        segs.append(np.concatenate([q[:-1], q[1:]], 1))

    P = np.concatenate(pos).astype('<f4') if pos else np.zeros((0, 3), '<f4')
    T = np.concatenate(idx).astype('<u4') if idx else np.zeros((0, 3), '<u4')
    S = np.concatenate(segs).astype('<f4') if segs else np.zeros((0, 6), '<f4')
    info = [None] * len(faces)
    for r in pairs:
        if 0 <= r.get('our_face', -1) < len(info):
            info[r['our_face']] = [float(f'{r["dev_mm"]:.3g}'), {k: round(v, 9) for k, v in r['truth'].items()}]
    head = json.dumps({'kinds': KINDS, 'faces': faces, 'info': info, 'nv': len(P), 'nt': len(T), 'ns': len(S),
                       'box': [x0, y0, z0, x1, y1, z1]}, separators=(',', ':')).encode()
    head += b' ' * (-len(head) % 4)
    with open(path, 'wb') as out:
        out.write(b'SGV1' + struct.pack('<I', len(head)) + head + P.tobytes() + T.tobytes() + S.tobytes())


# ---------------------------------------------------------------------------------------------- thumbnails

THUMBS_PAGE = """<!doctype html><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script>
<body style="margin:0;background:#fff"><script type="module">
import { thumbnail } from './js/view.js';
const ids = new URLSearchParams(location.search).get('ids').split(',');
for (const id of ids) {
  try {
    const blob = await thumbnail(`parts/${id}/view.bin`, 720, 540);
    await fetch(`/__thumb/${id}`, { method: 'POST', body: blob });
  } catch (e) { await fetch(`/__thumb/${id}`, { method: 'POST', body: 'error ' + e }); }
}
await fetch('/__done', { method: 'POST' });
</script>"""


def render_thumbs(site, ids, timeout=600):
    """Draws parts/<id>/thumb.png with the site's own viewer (js/view.js `thumbnail`) in headless Chrome,
    which posts each PNG back to this server."""
    chrome = next((c for c in CHROME if c.exists()), None)
    if chrome is None or not ids:
        print('  thumbnails skipped: no Chrome or Edge' if chrome is None else '')
        return
    done = threading.Event()
    got = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(site), **k)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith('/__thumbs.html'):
                body = THUMBS_PAGE.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            if self.path.startswith('/__thumb/'):
                pid = self.path.split('/')[-1]
                if data[:4] == b'\x89PNG':
                    (site / 'parts' / pid / 'thumb.png').write_bytes(data)
                    got.append(pid)
                else:
                    print(f'  thumbnail {pid}: {data[:200].decode(errors="replace")}')
            elif self.path == '/__done':
                done.set()
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp(prefix='gallery-chrome-')
    url = f'http://127.0.0.1:{server.server_address[1]}/__thumbs.html?ids={",".join(ids)}'
    proc = subprocess.Popen([str(chrome), '--headless=new', f'--user-data-dir={profile}', '--no-first-run',
                             '--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--window-size=720,540',
                             url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    done.wait(timeout)
    proc.kill()
    server.shutdown()
    shutil.rmtree(profile, ignore_errors=True)
    print(f'  thumbnails: {len(got)}/{len(ids)}')


# ---------------------------------------------------------------------------------------------- corpora

def stl_triangles(data: bytes):
    if len(data) >= 84 and 84 + 50 * struct.unpack_from('<I', data, 80)[0] == len(data):
        return struct.unpack_from('<I', data, 80)[0]
    return data.count(b'endfacet')


def oneshot_jobs(args):
    """(id, ours, original, input stl, extra row fields) for every one-shot export with a findable original."""
    jobs = []
    for stl in sorted(args.oneshot_in.glob('*.stl')):
        pid = stl.stem
        ours = args.oneshot_out / f'{pid}.step'
        model, _, part_idx = pid.partition('_')
        hits = list((args.originals / model).glob(f'{model}_*_step_{part_idx}.step'))
        if not hits:
            continue
        info, type_count = {}, None
        rj = args.oneshot_out / f'{pid}.json'
        if rj.exists():
            r = json.loads(rj.read_text())
            info = {'paint_secs': r.get('paint_secs'), 'knit_secs': r.get('knit_secs'), 'groups': r.get('groups'),
                    'tier': r.get('tier')}
            type_count = r.get('typeCount')
            if r.get('repair'):                         # studioExport --repair: the first export was not analytic
                info.update(repaired=True, repair_kept=len(r['repair'].get('kept', [])),
                            repair_secs=r['repair'].get('secs'), first_tier=r['first'].get('tier'))
        jobs.append({'id': pid, 'ours': ours, 'original': hits[0], 'stl': stl, 'type_count': type_count,
                     'row': {'corpus': 'oneshot', 'title': f'ABC {model} · part {int(part_idx)}',
                             'credit': 'ABC dataset (Onshape public documents); copyright stays with the creator',
                             'link': 'https://deep-geometry.github.io/abc-dataset/',
                             'mesher': 'Onshape', **info}})
    return jobs


def painted_jobs(args):
    jobs = []
    if not args.painted or not args.painted.exists():
        return jobs
    waiting = 0
    for d in sorted(p for p in args.painted.iterdir() if p.is_dir()):
        ours, original = d / 'export.step', d / 'original.step'
        if not original.exists():
            print(f'  painted/{d.name}: needs original.step')
            continue
        if not ours.exists():
            waiting += 1
            continue
        meta = json.loads((d / 'meta.json').read_text()) if (d / 'meta.json').exists() else {}
        row = {'corpus': 'painted', 'title': meta.get('title', d.name), 'credit': meta.get('credit'),
               'link': meta.get('link'), 'license': meta.get('license'), 'mesher': meta.get('mesher')}
        stl = next((p for p in (d / f'{d.name}.stl', d / 'input.stl') if p.exists()), None)
        stl_bytes = stl.read_bytes() if stl else None
        rz = d / 'report.zip'
        if rz.exists():
            with zipfile.ZipFile(rz) as z:
                rep = json.loads(z.read('report.json'))
                if stl_bytes is None and 'part.stl' in z.namelist():
                    stl_bytes = z.read('part.stl')
            groups = rep.get('groups', [])
            row['groups'] = len(groups)
            row['hand_groups'] = sum(1 for g in groups if (g.get('origin') or {}).get('by') == 'stroke')
            row['auto_groups'] = sum(1 for g in groups if (g.get('origin') or {}).get('by') == 'auto-paint')
        if stl_bytes is None:
            print(f'  painted/{d.name}: no mesh (input.stl, or report.zip with the mesh)')
            continue
        jobs.append({'id': 'p-' + ''.join(c if c.isalnum() or c in '-_' else '-' for c in d.name).lower(),
                     'ours': ours, 'original': original, 'stl_bytes': stl_bytes, 'row': row})
    if waiting:
        print(f'  painted: {waiting} folders waiting for export.step')
    return jobs


def row_for(job, rep):
    t, o = rep['truth'], rep['ours']
    stl = job.get('stl_bytes') or job['stl'].read_bytes()
    return {'id': job['id'], **{k: v for k, v in job['row'].items() if v is not None},
            'triangles': stl_triangles(stl), 'faces': t['faces'], 'types': t['types'],
            'edges': [t['edges'], o['edges']], 'vertices': [t['vertices'], o['vertices']],
            'topology_identical': rep['topology_identical'], 'max_dev_mm': rep['max_dev_mm'],
            'vol_rel_err': rep['volume_rel_err'], 'param_err': rep['max_param_err'],
            'diag_mm': rep['diag_mm'], 'volume_mm3': t['volume_mm3']}


def write_part(site, job, rep):
    """parts/<id>/view.bin and <id>.zip. Both are byte-for-byte the same for the same inputs, so a rebuild
    leaves unchanged parts unchanged in the site's git history."""
    d = site / 'parts' / job['id']
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"{job['id']}.stl").exists():             # it was a miss: its thumbnail shows the original
        for stale in (f"{job['id']}.stl", 'view-ours.bin', 'thumb.png'):
            (d / stale).unlink(missing_ok=True)
    view_bin(job['ours'], d / 'view.bin', rep.get('faces', ()))
    write_zip(d / f"{job['id']}.zip",
              [('input.stl', job.get('stl_bytes') or job['stl'].read_bytes()),
               ('export.step', Path(job['ours']).read_bytes()),
               ('original.step', Path(job['original']).read_bytes()),
               ('match.json', json.dumps(rep, indent=1).encode())])
    return job['id']


def write_zip(path, files):
    """Fixed dates, so the same files give the same bytes."""
    with zipfile.ZipFile(path, 'w') as z:
        for name, data in files:
            z.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), data,
                       compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def labels_json(labels_dir, pid):
    """labels.json: the original face of every STL triangle (`triangle_face`, in the STL's order) and each face's
    surface type as ABC stores it (`face_types`). Faces are numbered 0..n-1, n being the original STEP's face
    count; the numbering is ABC's feature file's, not the STEP's face order."""
    import numpy as np
    fid = np.fromfile(labels_dir / f'{pid}_onshape.fid', np.int32)
    typ = np.fromfile(labels_dir / f'{pid}_onshape.typ', np.uint8)
    face_type = np.zeros(int(fid.max()) + 1, np.int64)
    face_type[fid] = typ                                # every triangle of a face carries its face's type
    return json.dumps({'face_types': [ABC_TYPES[t] for t in face_type], 'triangle_face': fid.tolist()},
                      separators=(',', ':')).encode()


def original_summary(path):
    """{'faces', 'types', 'diag_mm'} of an original STEP, step_match's way, for a part with no export."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.GeomAdaptor import GeomAdaptor_Surface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from step_match import KIND, read_step, shape_map
    shape = read_step(str(path))
    types = {}
    for f in shape_map(shape, TopAbs_FACE):
        k = KIND.get(GeomAdaptor_Surface(BRep_Tool.Surface_s(TopoDS.Face_s(f))).GetType(), 'other')
        types[k] = types.get(k, 0) + 1
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return {'faces': sum(types.values()), 'types': dict(sorted(types.items())),
            'diag_mm': math.dist((x0, y0, z0), (x1, y1, z1))}


def write_miss(site, labels_dir, job, rep):
    """A one-shot miss's folder: view.bin (the original), view-ours.bin (our export, when ours_viewable), <id>.stl
    (the input, which its page opens in Untessellator) and <id>.zip (original.step, labels.json, match.json, and
    export.step when viewable). The same inputs give the same bytes."""
    pid = job['id']
    d = site / 'parts' / pid
    if d.exists() and not (d / f'{pid}.stl').exists():  # it was a match: its thumbnail shows our export
        (d / 'thumb.png').unlink(missing_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    view_bin(str(job['original']), d / 'view.bin')
    ours = ours_viewable(rep)
    if ours:
        view_bin(str(job['ours']), d / 'view-ours.bin', rep.get('faces', ()))
    else:
        (d / 'view-ours.bin').unlink(missing_ok=True)
    stl = job['stl'].read_bytes()
    if not (d / f'{pid}.stl').exists() or (d / f'{pid}.stl').read_bytes() != stl:
        (d / f'{pid}.stl').write_bytes(stl)
    files = [('original.step', Path(job['original']).read_bytes()), ('labels.json', labels_json(labels_dir, pid))]
    if rep:
        files.append(('match.json', json.dumps(rep, indent=1).encode()))
    if ours:
        files.append(('export.step', Path(job['ours']).read_bytes()))
    write_zip(d / f'{pid}.zip', files)
    return pid


def missed_row(job, rep, truth, painted):
    """A gallery.json row for a one-shot miss. `truth` is the original's summary when there is no report;
    `painted` the id of its matching hand-painted part, if any."""
    t = (rep or {}).get('truth') or truth
    o = (rep or {}).get('ours') or {}
    r = job['row']
    diff = {k: o['types'].get(k, 0) - t['types'].get(k, 0) for k in KINDS
            if o and o['types'].get(k, 0) != t['types'].get(k, 0)}
    groups = {('bspline' if k == 'freeform' else k): v for k, v in (job.get('type_count') or {}).items() if v}
    row = {'id': job['id'], 'corpus': 'missed', **{k: r[k] for k in ('title', 'credit', 'link', 'mesher')},
           'triangles': stl_triangles(job['stl'].read_bytes()), 'faces': t['faces'], 'types': t['types'],
           'reason': reason_key(rep), 'detail': (rep or {}).get('reason') or None,
           'ours_faces': o.get('faces'), 'ours_types': o.get('types'), 'ours_valid': o.get('valid'),
           'ours_solids': [t.get('solids'), o.get('solids')] if o else None,
           'type_diff': diff if o else None, 'types_off': sum(abs(v) for v in diff.values()) if o else None,
           'groups': r.get('groups'), 'group_types': groups or None, 'ours_view': ours_viewable(rep),
           'max_dev_mm': (rep or {}).get('max_dev_mm'), 'diag_mm': (rep or {}).get('diag_mm') or t.get('diag_mm'),
           'tier': r.get('tier'), 'paint_secs': r.get('paint_secs'), 'knit_secs': r.get('knit_secs'),
           'repaired': r.get('repaired'), 'painted': painted}
    return {k: v for k, v in row.items() if v is not None}


def results_rows(oneshot, reps, truths):
    """data/results.csv and the corpus's baseline: corpus_score.py's columns, then how the one-shot run went."""
    rows = []
    for j in oneshot:
        rep = reps.get(j['id'])
        r = result_row(j['id'], rep, truths.get(j['id']))
        r.update(export_tier=j['row'].get('tier') or '', paint_secs=j['row'].get('paint_secs') or '',
                 export_secs=j['row'].get('knit_secs') or '', repaired='yes' if j['row'].get('repaired') else '')
        rows.append(r)
    return rows


def csv_text(rows):
    import csv
    out = io.StringIO()
    w = csv.DictWriter(out, COLUMNS + ['export_tier', 'paint_secs', 'export_secs', 'repaired'], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


CORPUS_README = """# Untessellator test corpus {name}

{n} parts for testing mesh-to-CAD conversion: each one is a triangle mesh and the CAD part it came from. It is
the one-shot set of the Untessellator Gallery, https://gallery.untessellator.com/, where you can look at every
part before downloading.

## What's in it

- `stl/<id>.stl`: the input. Binary STL in millimetres.
- `original/<id>.step`: the original CAD. A conversion should give this back.
- `labels/<id>.json`: the original face of every triangle. `triangle_face[i]` is the face of STL triangle `i`,
  and `face_types[f]` is face `f`'s surface type as ABC stores it (Plane, Cylinder, Cone, Sphere, Torus,
  Revolution, Extrusion, BSpline, Other). Faces are numbered 0 to n-1, where n is the original STEP's face count.
  The numbers are ABC's, not the order of the faces in the STEP file.
- `results-{short}.csv`: how Untessellator did on each part at commit {short}: {matched} of {n} matched.
  The gallery's `data/results.csv` always has the latest run.

## What counts as a match

A converted STEP matches its original when all of these hold:

1. Same solids: as many solids as the original, each valid and closed.
2. Same faces: exactly as many faces as the original, with exactly as many of each surface type.
3. One to one: every face pairs with a face of the same type in the original.
4. Within 1 µm: every pair is within 0.001 mm of each other, both ways, measured on the trimmed faces. The
   originals declare an uncertainty of 1e-6 m.
5. Same volume, to within a 1 µm skin over the whole surface.

## Score your own

1. Convert every `stl/<id>.stl` to `<id>.step` (or `<id>.stp`), all in one folder, with any tool.
2. In a checkout of https://github.com/h0witzer/Untessellator, with Python 3.10 or later:

       pip install numpy cadquery-ocp
       python ml/corpus_score.py <this folder> <your folder>

   It prints how many matched, why the rest missed, and which parts changed against `results-{short}.csv`,
   and writes `results.csv` into your folder.

To run Untessellator itself on every part, in the same checkout after `npm install`:

    for f in <this folder>/stl/*.stl; do node test/studioExport.mjs out "$f" --repair; done
    python ml/corpus_score.py <this folder> out

That is the gallery's one-shot run: Auto-paint, Export STEP, then Repair and Export STEP again when the first
export isn't every face analytic. Half the parts take under 15 seconds, and the whole set about 5 hours one part
at a time.

## About the parts

- They come from the ABC dataset's Onshape exports. None of them was used to train or tune Untessellator.
- The meshes have evenly sized triangles. STL downloads from most CAD programs have long, thin ones instead.
- Most faces are planes and cylinders. {freeform} parts have a B-spline, revolved or extruded face, which
  Untessellator can't yet reproduce exactly.

## Credits

The parts come from the ABC dataset (Koch et al., "ABC: A Big CAD Model Dataset For Geometric Deep Learning",
CVPR 2019), https://deep-geometry.github.io/abc-dataset/, which collects public Onshape documents. Copyright stays
with each part's creator, under Onshape's Terms of Use for public documents. The labels come from ABC's feature
files.
"""


def write_corpus(args, oneshot, reps, truths, engine):
    """<work>/corpus/untessellator-<name>.zip, the test corpus. Returns (path, bytes)."""
    rows = results_rows(oneshot, reps, truths)
    short = (engine or 'unknown')[:7]
    freeform = sum(1 for j in oneshot
                   if set(((reps.get(j['id']) or {}).get('truth') or truths.get(j['id']) or {}).get('types', {}))
                   - {'plane', 'cylinder', 'cone', 'sphere', 'torus'})
    readme = CORPUS_README.format(name=args.corpus_name, n=len(oneshot), short=short, freeform=freeform,
                                  matched=sum(1 for r in rows if r['result'] == 'match'))
    out = args.work / 'corpus' / f'untessellator-{args.corpus_name}.zip'
    out.parent.mkdir(parents=True, exist_ok=True)
    top = args.corpus_name
    with zipfile.ZipFile(out, 'w') as z:
        def put(name, data):
            z.writestr(zipfile.ZipInfo(f'{top}/{name}', date_time=(2026, 1, 1, 0, 0, 0)), data,
                       compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        put('README.md', readme.encode())
        put(f'results-{short}.csv', csv_text(rows).encode())
        for j in oneshot:
            put(f"stl/{j['id']}.stl", j['stl'].read_bytes())
            put(f"original/{j['id']}.step", Path(j['original']).read_bytes())
            put(f"labels/{j['id']}.json", labels_json(args.labels, j['id']))
    print(f'  corpus: {out} ({out.stat().st_size / 1e6:.0f} MB)')
    return out, out.stat().st_size


def one_shot_types(args, pid):
    """The one-shot match report of a part, and its face types: (report, original's, one-shot's)."""
    rep = json.loads((args.work / 'match' / f'{pid}.json').read_text())
    return rep, rep.get('truth', {}).get('types', {}), rep.get('ours', {}).get('types', {})


def group_types(args, pid):
    """The one-shot auto-paint's groups by type (studioExport's typeCount, freeform as bspline), or {}. An export
    that fell back to facets has thousands of planar faces; its groups say how close the painting was."""
    rj = args.oneshot_out / f'{pid}.json'
    counts = json.loads(rj.read_text()).get('typeCount') if rj.exists() else None
    return {('bspline' if k == 'freeform' else k): v for k, v in (counts or {}).items()}


def notes(args, pid):
    """A queue folder's NOTES.txt: why the one-shot missed, the face types side by side, and how to paint it."""
    rep, t, o = one_shot_types(args, pid)
    g = group_types(args, pid)
    rows = [f'  {k:10} original {t.get(k, 0):4}   one-shot STEP {o.get(k, 0):6}   auto-paint groups {g.get(k, 0):4}'
            for k in KINDS if t.get(k) or o.get(k) or g.get(k)]
    return (f"{pid}: the one-shot export missed because {rep.get('reason')}.\n\n" + '\n'.join(rows) +
            f'\n\nTo paint it: open {pid}.stl in Untessellator, press Auto-paint, repaint the faces that are wrong, then\n'
            f'Export STEP and Save STEP ({pid}.stp), and press the flag button for the report. Both land in your\n'
            'downloads; ml/gallery_build.py --collect moves them here as export.step and report.zip and checks the\n'
            'export against original.step. QUEUE.md, one folder up, says how it did.\n')


ANALYTIC = {'plane', 'cylinder', 'cone', 'sphere', 'torus'}


def showcase(misses):
    """The painting queue's default order: the misses a person can bring to a match, the most features first.
    Reachable means an original of analytic faces only (a freeform fit doesn't come within 1 µm of a B-spline,
    and Untessellator makes no extrusions or revolutions) and auto-paint groups within a quarter of the original's
    face count by type, but not all of them right while the export's types are off: then the export changed
    the types, which painting doesn't fix. Features are faces, with curved ones (holes, bosses, chamfers,
    fillets) counted thrice."""
    reach = [m for m in misses if m['analytic'] and m['groups_off'] is not None and m['faces'][0]
             and m['groups_off'] <= 0.25 * m['faces'][0] and not (m['groups_off'] == 0 and m['types_off'] > 0)]
    return sorted(reach, key=lambda m: -(m['faces'][0] + 2 * m['curved']))


def queue_misses(args, misses, n, first=()):
    """Tops the painting queue up to n folders from misses, in order: <painted>/<id>/ for each miss that has no
    folder yet, with <id>.stl (so Untessellator saves <id>.stp), original.step, meta.json and NOTES.txt (what
    differs). The misses named in first get a folder whatever n is. Painting one means getting Untessellator's
    export.step and report.zip there (--collect)."""
    args.painted.mkdir(parents=True, exist_ok=True)
    waiting = [d for d in args.painted.iterdir() if d.is_dir() and not (d / 'export.step').exists()]
    for d in waiting:                       # a folder from before the mesh was named after the part
        if (d / 'input.stl').exists() and not (d / f'{d.name}.stl').exists() and (args.work / 'match' / f'{d.name}.json').exists():
            (d / 'input.stl').rename(d / f'{d.name}.stl')
            (d / 'NOTES.txt').write_text(notes(args, d.name))
    made = 0
    picked = [m for pid in first for m in misses if m['id'] == pid]
    for m in picked + [m for m in misses if m['id'] not in first]:
        if made >= n - len(waiting) and m['id'] not in first:
            break
        if (args.painted / m['id']).exists():
            continue
        make_folder(args, m)
        made += 1
    return made


def make_folder(args, m):
    """<painted>/<id>/ for the one-shot miss m (a misses.json row): <id>.stl, original.step, meta.json, NOTES.txt."""
    d = args.painted / m['id']
    d.mkdir(parents=True)
    shutil.copyfile(m['stl'], d / f"{m['id']}.stl")
    shutil.copyfile(m['original'], d / 'original.step')
    model, _, part_idx = m['id'].partition('_')
    (d / 'meta.json').write_text(json.dumps({
        'title': f'ABC {model} · part {int(part_idx)}', 'mesher': 'Onshape',
        'credit': 'ABC dataset (Onshape public documents); copyright stays with the creator',
        'link': 'https://deep-geometry.github.io/abc-dataset/'}, indent=1))
    if (args.work / 'match' / f"{m['id']}.json").exists():
        (d / 'NOTES.txt').write_text(notes(args, m['id']))
    return d


def collect(args, src):
    """Moves Untessellator's downloads for the painting queue from src (the browser's downloads folder) into the
    queue's folders: a folder's newest <id>.stp / <id>.step / "<id> (n).stp" becomes its export.step, and each
    Untessellator-report-*.zip becomes report.zip of the one folder whose mesh has the report's input triangle
    count (the import repair's triangles_in; the mesh's count when nothing was repaired). Several folders with
    that count: the one whose STEP was saved last before the report. A file older than the one it would replace
    is left alone, and a report that fits no folder stays where it is. A one-shot miss (misses.json) with a STEP in
    src and no folder gets one first: a part opened from its gallery page and exported, picked by hand."""
    misses = json.loads((args.work / 'misses.json').read_text()) if (args.work / 'misses.json').exists() else []
    stems = {p.stem.split(' (')[0] for p in src.iterdir() if p.suffix.lower() in ('.stp', '.step')}
    for m in misses:
        if m['id'] in stems and not (args.painted / m['id']).exists():
            make_folder(args, m)
            print(f"  new painting folder {m['id']} (its STEP is in {src})")
    folders = {d.name: d for d in args.painted.iterdir() if d.is_dir()} if args.painted.exists() else {}
    moved = []
    for pid, d in folders.items():
        steps = [p for p in src.iterdir() if p.suffix.lower() in ('.stp', '.step')
                 and (p.stem == pid or p.stem.startswith(f'{pid} ('))]
        if not steps:
            continue
        newest = max(steps, key=lambda p: p.stat().st_mtime)
        target = d / 'export.step'
        if not target.exists() or newest.stat().st_mtime > target.stat().st_mtime:
            shutil.move(newest, target)                 # Downloads is often on another drive
            moved.append(f'{pid}/export.step  <- {newest.name}')
    tris = {}
    for pid, d in folders.items():
        stl = next((p for p in (d / f'{pid}.stl', d / 'input.stl') if p.exists()), None)
        if stl:
            tris[pid] = stl_triangles(stl.read_bytes())
    left = 0
    for z in sorted(src.glob('Untessellator-report-*.zip'), key=lambda p: p.stat().st_mtime):
        try:
            with zipfile.ZipFile(z) as f:
                mesh = json.loads(f.read('report.json')).get('mesh') or {}
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError):
            continue
        count = (mesh.get('repair') or {}).get('triangles_in') or mesh.get('triangles')
        fits = [pid for pid, n in tris.items() if n == count]
        when = z.stat().st_mtime
        if len(fits) > 1:
            saved = sorted(((folders[p] / 'export.step').stat().st_mtime, p) for p in fits
                           if (folders[p] / 'export.step').exists())
            fits = [p for m, p in saved if m <= when + 5][-1:]
        if len(fits) != 1:
            left += 1
            continue
        target = folders[fits[0]] / 'report.zip'
        if not target.exists() or when > target.stat().st_mtime:
            shutil.move(z, target)
            moved.append(f'{fits[0]}/report.zip   <- {z.name}')
    for line in moved:
        print(f'  collected {line}')
    if left:
        print(f'  left {left} report(s) in {src} that fit no queue folder')
    return moved


def write_queue(args, queue, reps):
    """painted/QUEUE.md: the folders still to paint, then the painted ones, each in the queue's order, with how far
    the one-shot auto-paint's groups were from the original (by type) and how its painted export did."""
    order = {m['id']: i for i, m in enumerate(queue)}
    folders = sorted((d for d in args.painted.iterdir() if d.is_dir()),
                     key=lambda d: ((d / 'export.step').exists(), order.get(d.name, 1e9), d.name))
    rows = []
    for d in folders:
        if not (args.work / 'match' / f'{d.name}.json').exists():
            continue
        _, t, o = one_shot_types(args, d.name)
        diff = lambda c: ', '.join(f'{k} {t.get(k, 0)} → {c.get(k, 0)}' for k in KINDS if t.get(k, 0) != c.get(k, 0))
        off = diff(group_types(args, d.name) or o)
        off = off or (f'groups right; the export: {diff(o)}' if diff(o) else 'types right')
        off = f"{sum(t.values())} faces: {off}"
        rep = reps.get('p-' + ''.join(c if c.isalnum() or c in '-_' else '-' for c in d.name).lower())
        status = ('waiting' if not (d / 'export.step').exists() else
                  'not checked yet' if rep is None else
                  f"missed: {rep.get('reason')}" if not rep.get('match') else
                  '**matches**, on the site' + ('' if (d / 'report.zip').exists() else
                                                ' (no report.zip: the hand-painted count is missing)'))
        rows.append(f'| {len(rows) + 1} | `{d.name}` | {off} | {status} |')
    (args.painted / 'QUEUE.md').write_text(
        '# Painting queue\n\n'
        'One-shot misses to paint by hand, the ones still to paint first, in queue order (picks named with\n'
        '--queue-add, then by default the most features first). "Auto-paint vs original" counts groups by type,\n'
        'original → auto-paint.\n'
        'For each part:\n\n'
        '1. Open `<id>.stl` from its folder in Untessellator (https://untessellator.com), press Auto-paint, and repaint\n'
        '   the faces that are wrong. NOTES.txt in the folder has the counts.\n'
        '2. Export STEP, then Save STEP: it downloads as `<id>.stp`.\n'
        '3. Press the flag button for the report (no picture or mesh needed), and close the GitHub tab it opens.\n\n'
        'After a few, from the Untessellator repo:\n\n'
        f'    D:/abc-data/venv/Scripts/python.exe ml/gallery_build.py --collect\n\n'
        'It moves each part\'s STEP and report from your Downloads into its folder, checks every painted export\n'
        'against its original, refreshes this list and the gallery\'s "Painted by hand" tab, and tops the queue\n'
        'back up. Commit and push the gallery to publish.\n\n'
        '| # | Part | Auto-paint vs original | Status |\n|---|---|---|---|\n' + '\n'.join(rows) + '\n',
        encoding='utf-8')


def miss_row(job, rep):
    t, o = rep.get('truth', {}), rep.get('ours', {})
    off = sum(abs(t.get('types', {}).get(k, 0) - o.get('types', {}).get(k, 0))
              for k in set(t.get('types', {})) | set(o.get('types', {})))
    tt = t.get('types', {})
    g = {('bspline' if k == 'freeform' else k): v for k, v in (job.get('type_count') or {}).items()}
    return {'id': job['id'], 'stl': str(job.get('stl', '')), 'original': str(job['original']),
            'reason': rep.get('reason'), 'faces': [t.get('faces'), o.get('faces')], 'types_off': off,
            'groups_off': sum(abs(tt.get(k, 0) - g.get(k, 0)) for k in set(tt) | set(g)) if g else None,
            'curved': (t.get('faces') or 0) - tt.get('plane', 0),
            'analytic': {k for k, v in tt.items() if v} <= ANALYTIC, 'max_dev_mm': rep.get('max_dev_mm')}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--site', type=Path, default=Path(__file__).resolve().parents[2] / 'Untessellator-Gallery',
                    help='the gallery site checkout (default: Untessellator-Gallery beside this repo)')
    ap.add_argument('--work', type=Path, default=Path('D:/abc-data/lab/gallery'))
    ap.add_argument('--oneshot-in', type=Path, default=Path('D:/abc-data/lab/gallery/in'))
    ap.add_argument('--oneshot-out', type=Path, default=Path('D:/abc-data/lab/gallery/out'))
    ap.add_argument('--originals', type=Path, default=Path('D:/abc-data/step'))
    ap.add_argument('--painted', type=Path, default=Path('D:/abc-data/lab/gallery/painted'))
    ap.add_argument('--labels', type=Path, default=Path('D:/abc-data/onshape_eval'),
                    help="the one-shot set's per-triangle labels, <id>_onshape.fid/.typ (ml/export_abc_obj_eval.py)")
    ap.add_argument('--corpus', action='store_true',
                    help='also write the test corpus zip into <work>/corpus/ for the gallery release')
    ap.add_argument('--corpus-name', default='onshape300-v1', help="the corpus's name, also its release tag")
    ap.add_argument('--tol', type=float, default=1e-3,
                    help="largest face-to-face distance, mm (the originals' declared uncertainty)")
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--queue', type=int, default=10, help='keep this many one-shot misses waiting to be painted by hand')
    ap.add_argument('--queue-order', choices=['showcase', 'closest'], default='showcase',
                    help='which misses fill the queue: the most features a person can reach (showcase) or the closest')
    ap.add_argument('--queue-add', nargs='+', default=[], metavar='ID',
                    help='set up these one-shot misses for painting first, whatever --queue is, '
                         'also ones the queue order leaves out (harder ones)')
    ap.add_argument('--collect', type=Path, nargs='?', const=Path.home() / 'Downloads', default=None,
                    help="first move the painting queue's STEPs and reports out of this folder (default: Downloads)")
    ap.add_argument('--no-thumbs', action='store_true')
    ap.add_argument('--thumbs-only', action='store_true', help="redraw every thumbnail of the site's current parts")
    args = ap.parse_args(argv)
    (args.work / 'match').mkdir(parents=True, exist_ok=True)
    if args.thumbs_only:
        render_thumbs(args.site, [r['id'] for r in json.loads((args.site / 'data/gallery.json').read_text())['parts']])
        return 0

    if args.collect:
        collect(args, args.collect)
    oneshot = [j for j in oneshot_jobs(args)]
    painted = painted_jobs(args)
    exported = [j for j in oneshot if j['ours'].exists()] + painted
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as pool:
        reps = dict(pool.map(partial(run_match, tol=args.tol, work=args.work),
                             [(j['id'], str(j['ours']), str(j['original'])) for j in exported]))
    print(f'  matched {len(exported)} exports in {time.time() - t0:.0f} s')

    hits = [j for j in exported if reps[j['id']]['match']]
    # One-shot misses: every part that ran and didn't match, a part with no STEP as 'no export'. Each gets a page
    # (the "Not matched yet" tab) with the original's view and its STL, to open in Untessellator and paint.
    ran = lambda j: j['id'] in reps or Path(j['ours']).with_suffix('.json').exists()
    missed = [j for j in oneshot if ran(j) and not reps.get(j['id'], {}).get('match')]
    truths = {j['id']: original_summary(j['original']) for j in missed if 'truth' not in (reps.get(j['id']) or {})}
    keep = {j['id'] for j in hits} | {j['id'] for j in missed}
    parts = args.site / 'parts'
    if parts.exists():
        for d in parts.iterdir():
            if d.name not in keep:
                shutil.rmtree(d)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(partial(write_part, args.site), hits, [reps[j['id']] for j in hits]))
        list(pool.map(partial(write_miss, args.site, args.labels), missed, [reps.get(j['id']) for j in missed]))
    new = sorted(pid for pid in keep if not (parts / pid / 'thumb.png').exists())

    painted_hits = {j['id'] for j in hits if j['row']['corpus'] == 'painted'}
    painted_id = lambda name: 'p-' + ''.join(c if c.isalnum() or c in '-_' else '-' for c in name).lower()
    rows = [row_for(j, reps[j['id']]) for j in hits]
    rows += [missed_row(j, reps.get(j['id']), truths.get(j['id']),
                        painted_id(j['id']) if painted_id(j['id']) in painted_hits else None) for j in missed]
    for r in rows:
        r['zip_bytes'] = (parts / r['id'] / f"{r['id']}.zip").stat().st_size
        if r['corpus'] == 'missed':
            r['stl_bytes'] = (parts / r['id'] / f"{r['id']}.stl").stat().st_size
    rows.sort(key=lambda r: (r['corpus'], -r['faces']))

    def tally(corpus, jobs):
        """A job with no report yet is pending (one-shot: studioExport hasn't written its <id>.json), or a
        miss with 'no export' when it ran and wrote no STEP."""
        misses, pending = {}, 0
        for j in jobs:
            rep = reps.get(j['id'])
            if corpus == 'oneshot' and not ran(j):
                pending += 1
                continue
            key = reason_key(rep)
            if key:
                misses[key] = misses.get(key, 0) + 1
        matched = [j for j in jobs if reps.get(j['id'], {}).get('match')]
        return {'tried': len(jobs) - pending, 'pending': pending, 'exported': sum(1 for j in jobs if j['id'] in reps),
                'matched': len(matched), 'repaired': sum(1 for j in matched if j['row'].get('repaired')),
                'misses': dict(sorted(misses.items(), key=lambda kv: -kv[1]))}
    version = args.oneshot_out / 'CODE_VERSION'          # the engine commit the one-shot run used
    gallery = {
        'generated': time.strftime('%Y-%m-%d'),
        'engine': version.read_text().strip() if version.exists() else None,
        'criteria': {'tol_mm': args.tol},
        'corpora': {'oneshot': {**tally('oneshot', oneshot),
                                'set': 'ABC held-out Onshape exports: 300 parts that no model was trained or tuned on'},
                    'painted': tally('painted', painted),
                    'missed': {'parts': len(missed), 'painted': sum(1 for r in rows if r.get('painted'))}},
        'parts': rows,
    }
    zipped = args.work / 'corpus' / f'untessellator-{args.corpus_name}.zip'
    if args.corpus:
        write_corpus(args, oneshot, reps, truths, gallery['engine'])
    if zipped.exists():
        gallery['corpus'] = {'name': args.corpus_name, 'parts': len(oneshot), 'bytes': zipped.stat().st_size,
                             'url': f'https://github.com/{GALLERY_REPO}/releases/download/{args.corpus_name}/{zipped.name}'}
    (args.site / 'data').mkdir(parents=True, exist_ok=True)
    (args.site / 'data' / 'gallery.json').write_text(json.dumps(gallery, indent=1))
    (args.site / 'data' / 'results.csv').write_text(csv_text(results_rows(oneshot, reps, truths)), encoding='utf-8')

    # Closest first: wrong types are what painting fixes, and fewer wrong faces are quicker to fix.
    misses = [miss_row(j, reps.get(j['id']) or {'reason': 'no export'}) for j in missed]
    misses.sort(key=lambda m: (not (m['reason'] or '').startswith('face types differ'), m['types_off'],
                               abs((m['faces'][0] or 0) - (m['faces'][1] or 0)), m['faces'][0] or 0))
    (args.work / 'misses.json').write_text(json.dumps(misses, indent=1))
    queue = showcase(misses) if args.queue_order == 'showcase' else misses
    picks = [m for pid in args.queue_add for m in misses if m['id'] == pid]     # any miss, reachable or not
    queue = picks + [m for m in queue if m['id'] not in args.queue_add]
    queued = queue_misses(args, queue, args.queue, args.queue_add) if args.queue or args.queue_add else 0
    if args.painted.exists():
        write_queue(args, queue, reps)

    if not args.no_thumbs:
        render_thumbs(args.site, new)
    for c in ('oneshot', 'painted'):
        v = gallery['corpora'][c]
        print(f"  {c:8} matched {v['matched']} of {v['tried']} ({v['exported']} exported)")
    v = gallery['corpora']['missed']
    print(f"  missed   {v['parts']} pages, {v['painted']} of them matched by hand since")
    if queued:
        print(f'  {queued} new folders to paint in {args.painted}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
