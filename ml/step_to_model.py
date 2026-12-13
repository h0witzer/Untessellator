"""A STEP file's solids, read by OCCT, as the B-rep record our own writer and checker take (rust/brep/src/model.rs).

Test input only (never shipped): it lets rust/brep's STEP writer be judged on geometry that is exact by definition,
the 300 Onshape originals, with no construction in between. Each solid: vertex points; faces, each its surface
(an analytic one framed as STEP frames it, else a B-spline, rational where the source is) with its sense (outward
normal = Su x Sv) and its loops of edge uses; edges, each its 3D curve (exact line, circle or ellipse, else a
B-spline over the edge's own range) from v0 to v1, with OCCT's seam and degenerate edges marked so the writer can
leave them out as the originals do; shells (the first the outer, the rest voids).

    python ml/step_to_model.py <out dir> <file.step>...     (one JSON line per file on stdout)
"""
import json
import math
import os
import sys
import time

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface, Geom_RectangularTrimmedSurface, Geom_TrimmedCurve
from OCP.GeomAbs import (GeomAbs_BSplineCurve, GeomAbs_BSplineSurface, GeomAbs_Circle, GeomAbs_Cone,
                         GeomAbs_Cylinder, GeomAbs_Ellipse, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere,
                         GeomAbs_Torus)
from OCP.Geom2d import Geom2d_TrimmedCurve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomConvert import GeomConvert
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape


def xyz(p):
    return [p.X(), p.Y(), p.Z()]


def index_map(shape, kind):
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def explore(shape, kind):
    ex = TopExp_Explorer(shape, kind)
    while ex.More():
        yield ex.Current()
        ex.Next()


def bspline_curve(c):
    """A Geom_BSplineCurve as {p, knots (flat), poles, weights?}, made non-periodic first."""
    if c.IsPeriodic():
        c = c.Copy()
        c.SetNotPeriodic()
    knots = []
    for i in range(1, c.NbKnots() + 1):
        knots += [c.Knot(i)] * c.Multiplicity(i)
    out = {'p': c.Degree(), 'knots': knots, 'poles': [xyz(c.Pole(i)) for i in range(1, c.NbPoles() + 1)]}
    if c.IsRational():
        out['weights'] = [c.Weight(i) for i in range(1, c.NbPoles() + 1)]
    return out


def bspline_curve2(c):
    """A Geom2d_BSplineCurve as {p, knots (flat), poles [[u, v]], weights?}."""
    knots = []
    for i in range(1, c.NbKnots() + 1):
        knots += [c.Knot(i)] * c.Multiplicity(i)
    out = {'p': c.Degree(), 'knots': knots, 'poles': [[c.Pole(i).X(), c.Pole(i).Y()] for i in range(1, c.NbPoles() + 1)]}
    if c.IsRational():
        out['weights'] = [c.Weight(i) for i in range(1, c.NbPoles() + 1)]
    return out


def bspline_surface(s):
    if s.IsUPeriodic() or s.IsVPeriodic():
        s = s.Copy()
        if s.IsUPeriodic():
            s.SetUNotPeriodic()
        if s.IsVPeriodic():
            s.SetVNotPeriodic()
    flat = lambda n, k, m: sum(([k(i)] * m(i) for i in range(1, n + 1)), [])
    out = {
        'pu': s.UDegree(), 'pv': s.VDegree(),
        'tu': flat(s.NbUKnots(), s.UKnot, s.UMultiplicity), 'tv': flat(s.NbVKnots(), s.VKnot, s.VMultiplicity),
        'poles': [[xyz(s.Pole(i, j)) for j in range(1, s.NbVPoles() + 1)] for i in range(1, s.NbUPoles() + 1)],
    }
    if s.IsURational() or s.IsVRational():
        out['weights'] = [[s.Weight(i, j) for j in range(1, s.NbVPoles() + 1)] for i in range(1, s.NbUPoles() + 1)]
    return out


def surface(face):
    """(params, flip): the face's surface as the record frames it; flip when OCCT's frame is left-handed (its
    natural normal is then the opposite of the right-handed frame STEP writes)."""
    a = BRepAdaptor_Surface(face, False)
    t = a.GetType()
    if t in (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus):
        g = {GeomAbs_Plane: a.Plane, GeomAbs_Cylinder: a.Cylinder, GeomAbs_Cone: a.Cone, GeomAbs_Sphere: a.Sphere,
             GeomAbs_Torus: a.Torus}[t]()
        ax = g.Position()
        an = {'C': xyz(ax.Location()), 'z': xyz(ax.Direction()), 'x': xyz(ax.XDirection())}
        if t == GeomAbs_Plane:
            an['type'] = 'plane'
        elif t == GeomAbs_Cylinder:
            an.update(type='cylinder', R=g.Radius())
        elif t == GeomAbs_Cone:
            an.update(type='cone', R=g.RefRadius(), angle=g.SemiAngle())
        elif t == GeomAbs_Sphere:
            an.update(type='sphere', R=g.Radius())
        else:
            an.update(type='torus', R=g.MajorRadius(), r=g.MinorRadius())
        return {'analytic': an}, not ax.Direct()
    if t == GeomAbs_BSplineSurface:
        return bspline_surface(a.BSpline()), False
    # Bezier, extrusion, revolution, offset, other: the exact B-spline of the face's own (located) surface, over
    # the face's own parameter box where the surface is unbounded (an extrusion runs to infinity)
    loc = face.Location()
    s = BRep_Tool.Surface_s(face)
    try:
        b = GeomConvert.SurfaceToBSplineSurface_s(s)
    except Exception:  # noqa: BLE001 (OCP raises Standard_DomainError for an infinite surface)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        b = GeomConvert.SurfaceToBSplineSurface_s(Geom_RectangularTrimmedSurface(s, u0, u1, v0, v1))
    if not loc.IsIdentity():
        b = b.Transformed(loc.Transformation())
    return bspline_surface(b), False


def edge_curve(e):
    """The edge (FORWARD) as {exact: ...} or {curve: B-spline over [first, last]}."""
    a = BRepAdaptor_Curve(e)
    t = a.GetType()
    f, l = a.FirstParameter(), a.LastParameter()
    if t == GeomAbs_Line:
        g = a.Line()
        d = xyz(g.Direction())
        return {'exact': {'line': {'o': xyz(a.Value(f)), 'd': d, 'len': l - f}}}
    if t == GeomAbs_Circle:
        g = a.Circle()
        ax = g.Position()
        return {'exact': {'circle': {'c': xyz(ax.Location()), 'n': xyz(ax.Direction()), 'x': xyz(ax.XDirection()),
                                     'r': g.Radius()}}}
    if t == GeomAbs_Ellipse:
        g = a.Ellipse()
        ax = g.Position()
        return {'exact': {'ellipse': {'c': xyz(ax.Location()), 'n': xyz(ax.Direction()), 'x': xyz(ax.XDirection()),
                                      'a': g.MajorRadius(), 'b': g.MinorRadius()}}}
    if t == GeomAbs_BSplineCurve:
        c = a.BSpline()
        if abs(c.FirstParameter() - f) > 1e-12 or abs(c.LastParameter() - l) > 1e-12:
            c = c.Copy()
            c.Segment(f, l)
        return {'curve': bspline_curve(c)}
    # offset, Bezier, other: the exact B-spline of the edge's own (located) curve over its range
    b = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(a.Curve().Curve(), f, l))
    b = b.Transformed(a.Trsf())
    return {'curve': bspline_curve(b)}


def seam_circle(an, a, t):
    """The circle a seam of a torus or sphere (record params an) lies on, through its first vertex a and leaving it
    along t, as {c, n, x, r} running from a the way t points; None where the frame is degenerate."""
    dot = lambda p, q: sum(p[i] * q[i] for i in range(3))
    cross = lambda p, q: [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
    sub = lambda p, q: [p[i] - q[i] for i in range(3)]
    norm = lambda p: math.sqrt(dot(p, p))
    C, z = an['C'], an['z']
    z = [x / norm(z) for x in z]
    perp = lambda v: sub(v, [dot(v, z) * z[i] for i in range(3)])
    w = perp(sub(a, C))
    if norm(w) <= 1e-12 * an['R']:
        w = perp(t)  # a sphere's seam from its pole: the meridian it leaves along
    if norm(w) == 0 or norm(t) == 0:
        return None
    d = [x / norm(w) for x in w]
    side = cross(z, d)
    parallel = an['type'] == 'torus' and abs(dot(t, side)) > math.hypot(dot(t, d), dot(t, z))
    if parallel:
        c = [C[i] + dot(sub(a, C), z) * z[i] for i in range(3)]
        r = norm(sub(a, c))
        if r == 0:
            return None
        x, n = [v / r for v in sub(a, c)], z
    else:
        c = [C[i] + an['R'] * d[i] for i in range(3)] if an['type'] == 'torus' else list(C)
        r = an['r'] if an['type'] == 'torus' else an['R']
        x, n = d, cross(d, z)
    if dot(cross(n, sub(a, c)), t) < 0:
        n = [-v for v in n]
    return {'c': c, 'n': n, 'x': x, 'r': r}


def solid_record(solid, name):
    vmap, emap = index_map(solid, TopAbs_VERTEX), index_map(solid, TopAbs_EDGE)
    points = [xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(vmap.FindKey(i)))) for i in range(1, vmap.Extent() + 1)]
    edges = []
    for i in range(1, emap.Extent() + 1):
        e = TopoDS.Edge_s(emap.FindKey(i).Oriented(TopAbs_FORWARD))
        v0, v1 = TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)
        rec = {'v0': vmap.FindIndex(v0) - 1, 'v1': vmap.FindIndex(v1) - 1}
        if BRep_Tool.Degenerated_s(e):
            rec['degenerate'] = True
        else:
            rec.update(edge_curve(e))
        edges.append(rec)
    faces, face_of = [], {}
    shells = []
    outer = BRepClass3d.OuterShell_s(TopoDS.Solid_s(solid))
    shell_list = list(explore(solid, TopAbs_SHELL))
    shell_list.sort(key=lambda s: 0 if s.IsSame(outer) else 1)
    for sh in shell_list:
        ids = []
        for fs in explore(sh, TopAbs_FACE):
            fc = TopoDS.Face_s(fs)
            params, flip = surface(fc)
            sense = (fc.Orientation() == TopAbs_FORWARD) != flip
            ow = BRepTools.OuterWire_s(fc)
            bounds = []
            for ws in explore(fc, TopAbs_WIRE):
                w = TopoDS.Wire_s(ws)
                uses = []
                wx = BRepTools_WireExplorer(w, fc)
                while wx.More():
                    ce = wx.Current()
                    ei = emap.FindIndex(ce) - 1
                    uses.append({'e': ei, 'forward': ce.Orientation() == TopAbs_FORWARD})
                    if BRep_Tool.IsClosed_s(ce, fc) and not edges[ei].get('degenerate'):
                        edges[ei]['seam'] = {'face': len(faces)}
                    wx.Next()
                bounds.append({'outer': w.IsSame(ow), 'edges': uses,
                               'wraps': any(edges[u['e']].get('seam', {}).get('face') == len(faces) for u in uses)})
            # a wire through the face's seam winds round the period and bounds the face from outside; every other
            # wire of that face is then a hole (OCCT's OuterWire guesses on a periodic face)
            if any(b['wraps'] for b in bounds):
                for b in bounds:
                    b['outer'] = b['wraps']
                # on a face with a seam, each other edge's pcurve (the writer leaves the seam out and tells a loop
                # that winds round the period from a hole that only crossed the seam by these)
                for b in bounds:
                    for u in b['edges']:
                        e = edges[u['e']]
                        if e.get('degenerate') or e.get('seam', {}).get('face') == len(faces):
                            continue
                        if any(p['face'] == len(faces) for p in e.get('pcurves', [])):
                            continue
                        ce = TopoDS.Edge_s(emap.FindKey(u['e'] + 1).Oriented(TopAbs_FORWARD))
                        c2 = BRepAdaptor_Curve2d(ce, fc)
                        b2 = Geom2dConvert.CurveToBSplineCurve_s(Geom2d_TrimmedCurve(c2.Curve(), c2.FirstParameter(), c2.LastParameter()))
                        e.setdefault('pcurves', []).append({'face': len(faces), 'pc': bspline_curve2(b2)})
            for b in bounds:
                del b['wraps']
            ids.append(len(faces))
            faces.append({'params': params, 'sense': sense, 'bounds': bounds})
        shells.append(ids)
    # a seam on a cylinder or cone is a ruling, the line between its vertices (OCCT's reader sometimes gives it as an
    # approximating B-spline; the writer writes a seam it keeps as its own curve)
    for e in edges:
        sm = e.get('seam')
        if not sm or 'curve' not in e or e['v0'] == e['v1']:
            continue
        an = faces[sm['face']]['params'].get('analytic', {})
        kind = an.get('type')
        if kind in ('cylinder', 'cone'):
            a, b = points[e['v0']], points[e['v1']]
            d = [b[i] - a[i] for i in range(3)]
            n = math.sqrt(sum(x * x for x in d))
            if n > 0:
                del e['curve']
                e['exact'] = {'line': {'o': a, 'd': [x / n for x in d], 'len': n}}
    # a seam on a torus or sphere is a circle: a meridian (the isocurve round the tube, or pole to pole), or on a torus
    # a parallel round the axis; which one, from the way the edge leaves its first vertex (the two are perpendicular)
    for e in edges:
        sm = e.get('seam')
        if not sm or 'curve' not in e:
            continue
        an = faces[sm['face']]['params'].get('analytic', {})
        if an.get('type') not in ('torus', 'sphere'):
            continue
        c = e['curve']
        circ = seam_circle(an, points[e['v0']], [c['poles'][1][i] - c['poles'][0][i] for i in range(3)])
        if circ:
            del e['curve']
            e['exact'] = {'circle': circ}
    tol = ShapeAnalysis_ShapeTolerance().Tolerance(solid, 1)
    rec = {'name': name, 'tolerance': tol, 'points': points, 'faces': faces, 'edges': edges}
    if len(shells) > 1:
        rec['shells'] = shells
    return rec


def convert(path):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return None, 'unread'
    r.TransferRoots()
    shape = r.OneShape()
    solids = [solid_record(s, f'Body {i + 1}') for i, s in enumerate(explore(shape, TopAbs_SOLID))]
    if not solids:
        return None, 'no solid'
    return solids, None


if __name__ == '__main__':
    out_dir, files = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        row = {'stem': stem, 'file': path}
        try:
            solids, why = convert(path)
            if why:
                row['error'] = why
            else:
                row.update(solids=len(solids), faces=sum(len(s['faces']) for s in solids),
                           edges=sum(len(s['edges']) for s in solids),
                           tolerance=max(s['tolerance'] for s in solids))
                with open(os.path.join(out_dir, stem + '.brep.json'), 'w') as fh:
                    json.dump({'stem': stem, 'name': stem, 'solids': solids}, fh)
        except Exception as ex:  # noqa: BLE001 (a lab tool: one bad file must not stop the run)
            row['error'] = f'{type(ex).__name__}: {ex}'[:300]
        row['s'] = round(time.time() - t0, 2)
        print(json.dumps(row), flush=True)
