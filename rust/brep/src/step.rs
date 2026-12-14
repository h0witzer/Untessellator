//! STEP (AP214) text for the solids of a B-rep record (model.rs), written the way the files every reader takes are
//! written: the 300 Onshape (Parasolid) originals of the gallery corpus, which every kernel we test reads.
//!
//! - An exact edge (a LINE, CIRCLE or ELLIPSE) is its 3D curve alone, as the originals write every edge: a reader
//!   projects it onto its faces exactly. A fitted edge (a B-spline) carries its pcurves where the record has them
//!   (SURFACE_CURVE): it lies within the tolerance of its faces, not on them, and its pcurve is where it lies on each;
//!   a reader that projects it instead can land elsewhere on the face (OCCT and kentron did, on face-path builds).
//!   `Options::pcurves` false leaves every pcurve out.
//! - No seam edges where a reader lays the same seam itself: an exact line or circle on a cylinder, cone, sphere or
//!   torus, joining loops that wind round the period. Such a band is bounded by its loops alone (each closed edge
//!   with one vertex), all outer; a loop that ran through the seam is rejoined from its other edges. A fitted seam,
//!   or any seam on a B-spline, is geometry no reader has without it and stays (a plain edge used twice, or with
//!   pcurves a SEAM_CURVE); so does a seam whose leaving out would rejoin a hole across it: a reader puts its own
//!   seam through the band's vertices, and one through a hole cuts it.
//! - No degenerate edges: a bound that is only an apex or a pole is a VERTEX_LOOP.
//! - Voids: BREP_WITH_VOIDS, each void an ORIENTED_CLOSED_SHELL (.F.) of its faces turned to face out of the void
//!   (the shell's own outside), so that reversed they face out of the material.
//! - Numbers as the shortest text that reads back to the same double: nothing rounded on the way out.
//! - Millimetres; the declared uncertainty is the record's own tolerance (the largest of its solids').

use crate::model::{BoundIn, CurveIn, Doc, EdgeIn, ExactIn, ParamsIn, SolidIn, UseIn};
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Clone)]
pub struct Options {
    /// write each fitted edge's pcurves (SURFACE_CURVE, SEAM_CURVE) where the record has them (default true)
    pub pcurves: bool,
    /// the header's time stamp (ISO 8601); empty: none
    pub stamp: String,
}

impl Default for Options {
    fn default() -> Self {
        Options { pcurves: true, stamp: String::new() }
    }
}

/// A real as STEP writes it: the shortest decimal that reads back to the same double, with a point.
pub fn real(x: f64) -> Result<String, String> {
    if !x.is_finite() {
        return Err(format!("a number that is not finite ({x})"));
    }
    if x == 0.0 {
        return Ok("0.".to_string());
    }
    let s = format!("{x:?}");
    let (m, e) = match s.split_once('e') {
        Some((m, e)) => (m.to_string(), Some(e.to_string())),
        None => (s, None),
    };
    let m = if m.contains('.') { m.trim_end_matches('0').to_string() } else { format!("{m}.") };
    Ok(match e {
        Some(e) => format!("{m}E{e}"),
        None => m,
    })
}

fn text(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

struct W {
    out: String,
    id: usize,
    /// the one 2D context every pcurve is in, written at the first
    ctx2: Option<usize>,
}

impl W {
    fn add(&mut self, s: &str) -> usize {
        self.id += 1;
        let _ = writeln!(self.out, "#{}={};", self.id, s);
        self.id
    }
    fn point(&mut self, p: &[f64]) -> Result<usize, String> {
        let r = p.iter().map(|&x| real(x)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.add(&format!("CARTESIAN_POINT('',({}))", r.join(","))))
    }
    fn dir(&mut self, d: &[f64; 3]) -> Result<usize, String> {
        if d.iter().all(|&x| x == 0.0) {
            return Err("a direction of length 0".to_string());
        }
        let r = d.iter().map(|&x| real(x)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.add(&format!("DIRECTION('',({}))", r.join(","))))
    }
    fn place(&mut self, c: &[f64; 3], z: &[f64; 3], x: &[f64; 3]) -> Result<usize, String> {
        let (c, z, x) = (self.point(c)?, self.dir(z)?, self.dir(x)?);
        Ok(self.add(&format!("AXIS2_PLACEMENT_3D('',#{c},#{z},#{x})")))
    }
}

/// Flat knots -> (distinct knots, multiplicities).
fn knot_pairs(flat: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let (mut k, mut m) = (Vec::new(), Vec::<usize>::new());
    for &x in flat {
        if k.last() == Some(&x) {
            *m.last_mut().unwrap() += 1;
        } else {
            k.push(x);
            m.push(1);
        }
    }
    (k, m)
}

fn reals(xs: &[f64]) -> Result<String, String> {
    Ok(xs.iter().map(|&x| real(x)).collect::<Result<Vec<_>, _>>()?.join(","))
}

fn ints(xs: &[usize]) -> String {
    xs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn curve(w: &mut W, c: &CurveIn, dim: usize) -> Result<usize, String> {
    if c.knots.len() != c.poles.len() + c.p + 1 {
        return Err(format!("a B-spline of degree {} with {} poles and {} knots", c.p, c.poles.len(), c.knots.len()));
    }
    let poles = c.poles.iter().map(|q| if q.len() >= dim { w.point(&q[..dim]) } else { Err("a pole of too few numbers".to_string()) }).collect::<Result<Vec<_>, _>>()?;
    let poles = poles.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(",");
    let (k, m) = knot_pairs(&c.knots);
    let (ks, ms) = (reals(&k)?, ints(&m));
    Ok(match &c.weights {
        None => w.add(&format!("B_SPLINE_CURVE_WITH_KNOTS('',{},({poles}),.UNSPECIFIED.,.F.,.F.,({ms}),({ks}),.UNSPECIFIED.)", c.p)),
        Some(wt) => {
            if wt.len() != c.poles.len() {
                return Err("weights not one per pole".to_string());
            }
            w.add(&format!(
                "(BOUNDED_CURVE()B_SPLINE_CURVE({},({poles}),.UNSPECIFIED.,.F.,.F.)B_SPLINE_CURVE_WITH_KNOTS(({ms}),({ks}),.UNSPECIFIED.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE(({}))REPRESENTATION_ITEM(''))",
                c.p,
                reals(wt)?
            ))
        }
    })
}

fn surface(w: &mut W, p: &ParamsIn) -> Result<usize, String> {
    match p {
        ParamsIn::Analytic { analytic: a } => {
            let place = w.place(&a.c, &a.z, &a.x)?;
            let need = |v: Option<f64>, what: &str| v.ok_or_else(|| format!("a {} without its {what}", a.kind));
            Ok(match a.kind.as_str() {
                "plane" => w.add(&format!("PLANE('',#{place})")),
                "cylinder" => w.add(&format!("CYLINDRICAL_SURFACE('',#{place},{})", real(need(a.big_r, "radius")?)?)),
                "cone" => w.add(&format!("CONICAL_SURFACE('',#{place},{},{})", real(need(a.big_r, "radius")?)?, real(need(a.angle, "angle")?)?)),
                "sphere" => w.add(&format!("SPHERICAL_SURFACE('',#{place},{})", real(need(a.big_r, "radius")?)?)),
                "torus" => w.add(&format!("TOROIDAL_SURFACE('',#{place},{},{})", real(need(a.big_r, "major radius")?)?, real(need(a.r, "minor radius")?)?)),
                k => return Err(format!("no surface kind {k}")),
            })
        }
        ParamsIn::Spline(s) => {
            let (pu, pv) = (s.pu.unwrap_or(3), s.pv.unwrap_or(3));
            let nu = s.poles.len();
            let nv = s.poles.first().map_or(0, |r| r.len());
            if nu == 0 || s.poles.iter().any(|r| r.len() != nv) || s.tu.len() != nu + pu + 1 || s.tv.len() != nv + pv + 1 {
                return Err(format!("a B-spline surface of {nu} x {nv} poles, degrees {pu} {pv}, {} x {} knots", s.tu.len(), s.tv.len()));
            }
            let mut rows = Vec::with_capacity(nu);
            for r in &s.poles {
                let ids = r.iter().map(|q| w.point(q)).collect::<Result<Vec<_>, _>>()?;
                rows.push(format!("({})", ids.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(",")));
            }
            let rows = rows.join(",");
            let ((ku, mu), (kv, mv)) = (knot_pairs(&s.tu), knot_pairs(&s.tv));
            let knots = format!("({}),({}),({}),({})", ints(&mu), ints(&mv), reals(&ku)?, reals(&kv)?);
            Ok(match &s.weights {
                None => w.add(&format!("B_SPLINE_SURFACE_WITH_KNOTS('',{pu},{pv},({rows}),.UNSPECIFIED.,.F.,.F.,.F.,{knots},.UNSPECIFIED.)")),
                Some(wt) => {
                    if wt.len() != nu || wt.iter().any(|r| r.len() != nv) {
                        return Err("surface weights not one per pole".to_string());
                    }
                    let wrows = wt.iter().map(|r| Ok(format!("({})", reals(r)?))).collect::<Result<Vec<_>, String>>()?.join(",");
                    w.add(&format!(
                        "(BOUNDED_SURFACE()B_SPLINE_SURFACE({pu},{pv},({rows}),.UNSPECIFIED.,.F.,.F.,.F.)B_SPLINE_SURFACE_WITH_KNOTS({knots},.UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(({wrows}))REPRESENTATION_ITEM('')SURFACE())"
                    ))
                }
            })
        }
    }
}

/// The face's parameter periods (u, v): a closed direction's period, else infinite (a closed loop's travel along an
/// open direction is 0). A B-spline's: its knot range in each direction (a travel can only be a whole period where
/// the surface is closed, and is 0 where it is not).
fn periods(p: &ParamsIn) -> (f64, f64) {
    use std::f64::consts::TAU;
    match p {
        ParamsIn::Analytic { analytic: a } => match a.kind.as_str() {
            "cylinder" | "cone" | "sphere" => (TAU, f64::INFINITY),
            "torus" => (TAU, TAU),
            _ => (f64::INFINITY, f64::INFINITY),
        },
        ParamsIn::Spline(sp) => {
            let span = |t: &[f64]| if t.len() >= 2 { t[t.len() - 1] - t[0] } else { f64::INFINITY };
            (span(&sp.tu), span(&sp.tv))
        }
    }
}

/// Whether a loop of edge uses winds round the face's period (it bounds the face from outside) rather than only
/// crossing its seam (a hole): the travel of its edges' pcurves on the face, summed, is a whole number of periods.
/// None when an edge has no pcurve on the face.
fn winds(ring: &[(usize, bool)], face: usize, edges: &[EdgeIn], per: (f64, f64)) -> Option<bool> {
    let (mut du, mut dv) = (0.0, 0.0);
    for &(e, fwd) in ring {
        let pc = &edges[e].pcurves.iter().find(|p| p.face == face)?.pc;
        let (a, b) = (pc.poles.first()?, pc.poles.last()?);
        if a.len() < 2 || b.len() < 2 {
            return None;
        }
        let s = if fwd { 1.0 } else { -1.0 };
        du += s * (b[0] - a[0]);
        dv += s * (b[1] - a[1]);
    }
    Some(du.abs() > 0.5 * per.0 || dv.abs() > 0.5 * per.1)
}

/// One bound as written: a loop of edge uses, or one vertex.
enum Ring {
    Edges(Vec<(usize, bool)>),
    Vertex(usize),
}

fn ends(e: &EdgeIn, fwd: bool) -> (usize, usize) {
    if fwd {
        (e.v0, e.v1)
    } else {
        (e.v1, e.v0)
    }
}

/// A bound without the face's seam edges and the solid's degenerate ones, as the rings its other edges close.
/// None when they do not close (the bound is then written as it is, seams and all).
fn rings(b: &BoundIn, face: usize, edges: &[EdgeIn]) -> Option<Vec<Ring>> {
    let is_seam = |u: &UseIn| edges[u.e].seam.as_ref().is_some_and(|s| s.face == face);
    if !b.edges.iter().any(|u| is_seam(u) || edges[u.e].degenerate) {
        return Some(vec![Ring::Edges(b.edges.iter().map(|u| (u.e, u.forward)).collect())]);
    }
    let kept: Vec<&UseIn> = b.edges.iter().filter(|u| !is_seam(u)).collect();
    if kept.is_empty() {
        // only seams (a whole torus, or a closed B-spline closed both ways): the face is its whole surface, and a
        // face needs a bound, so it is the seams' vertex (as the originals write it)
        let u = b.edges.first()?;
        return Some(vec![Ring::Vertex(ends(&edges[u.e], u.forward).0)]);
    }
    // runs: maximal stretches of kept uses, each joined end to start (cyclically) to the next
    let n = kept.len();
    let joins = |i: usize| ends(&edges[kept[i].e], kept[i].forward).1 == ends(&edges[kept[(i + 1) % n].e], kept[(i + 1) % n].forward).0;
    let start = (0..n).find(|&i| !joins(i)).map(|i| (i + 1) % n);
    let mut runs: Vec<Vec<&UseIn>> = Vec::new();
    match start {
        None => runs.push(kept.clone()),
        Some(s) => {
            let mut cur = Vec::new();
            for k in 0..n {
                let i = (s + k) % n;
                cur.push(kept[i]);
                if !joins(i) {
                    runs.push(std::mem::take(&mut cur));
                }
            }
        }
    }
    // join open runs end to start into closed rings
    let first = |r: &Vec<&UseIn>| ends(&edges[r[0].e], r[0].forward).0;
    let last = |r: &Vec<&UseIn>| ends(&edges[r[r.len() - 1].e], r[r.len() - 1].forward).1;
    let mut out = Vec::new();
    while let Some(mut ring) = runs.pop() {
        while first(&ring) != last(&ring) {
            let t = last(&ring);
            let j = runs.iter().position(|r| first(r) == t)?;
            ring.extend(runs.swap_remove(j));
        }
        let live: Vec<(usize, bool)> = ring.iter().filter(|u| !edges[u.e].degenerate).map(|u| (u.e, u.forward)).collect();
        out.push(if live.is_empty() { Ring::Vertex(first(&ring)) } else { Ring::Edges(live) });
    }
    out.reverse();
    Some(out)
}

struct Solid<'a> {
    s: &'a SolidIn,
    vtx: HashMap<usize, usize>,
    edge: HashMap<usize, usize>,
    /// faces with a fitted edge whose pcurves are written: a reader takes those as they are and lays the exact
    /// edges' itself, so a seam it would lay could fall a period away from them (00000034_014's torus: v over 8.5
    /// rad); such a face keeps its seam, with its pcurves
    mixed: Vec<bool>,
}

impl<'a> Solid<'a> {
    fn vertex(&mut self, w: &mut W, v: usize) -> Result<usize, String> {
        if let Some(&id) = self.vtx.get(&v) {
            return Ok(id);
        }
        let p = self.s.points.get(v).ok_or_else(|| format!("no vertex {v}"))?;
        let pt = w.point(p)?;
        let id = w.add(&format!("VERTEX_POINT('',#{pt})"));
        self.vtx.insert(v, id);
        Ok(id)
    }

    fn edge(&mut self, w: &mut W, ei: usize, surf: &[usize], opts: &Options) -> Result<usize, String> {
        if let Some(&id) = self.edge.get(&ei) {
            return Ok(id);
        }
        let e = &self.s.edges[ei];
        let (v0, v1) = (self.vertex(w, e.v0)?, self.vertex(w, e.v1)?);
        let geom = match &e.exact {
            Some(ExactIn { line: Some(l), .. }) => {
                let len = l.len.filter(|x| *x > 0.0).unwrap_or_else(|| {
                    let (a, b) = (self.s.points[e.v0], self.s.points[e.v1]);
                    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                    if d > 0.0 {
                        d
                    } else {
                        1.0
                    }
                });
                let (o, d) = (w.point(&l.o)?, w.dir(&l.d)?);
                let v = w.add(&format!("VECTOR('',#{d},{})", real(len)?));
                w.add(&format!("LINE('',#{o},#{v})"))
            }
            Some(ExactIn { circle: Some(c), .. }) => {
                let place = w.place(&c.c, &c.n, &c.x)?;
                w.add(&format!("CIRCLE('',#{place},{})", real(c.r)?))
            }
            Some(ExactIn { ellipse: Some(c), .. }) => {
                let place = w.place(&c.c, &c.n, &c.x)?;
                w.add(&format!("ELLIPSE('',#{place},{},{})", real(c.a)?, real(c.b)?))
            }
            _ => {
                let c = e.curve.as_ref().ok_or_else(|| format!("edge {ei}: no curve"))?;
                curve(w, c, 3)?
            }
        };
        let geom = {
            let c3 = geom;
            // a kept seam: its two pcurves on its one face, the first for its forward use (SEAM_CURVE); an exact
            // seam only on a face that keeps it for its fitted edges' pcurves, an exact edge else none
            let pcs: Vec<(usize, &CurveIn)> = match &e.seam {
                Some(sm) if sm.pcurves.len() == 2 && sm.face < surf.len() && (e.exact.is_none() || self.mixed.get(sm.face).copied().unwrap_or(false)) => {
                    sm.pcurves.iter().map(|pc| (sm.face, pc)).collect()
                }
                Some(_) => Vec::new(),
                None if e.exact.is_some() => Vec::new(),
                None => e.pcurves.iter().filter(|p| p.face < surf.len()).map(|p| (p.face, &p.pc)).collect(),
            };
            {
                if opts.pcurves && !pcs.is_empty() {
                    let ctx2 = match w.ctx2 {
                        Some(c) => c,
                        None => {
                            let c = w.add("(GEOMETRIC_REPRESENTATION_CONTEXT(2)PARAMETRIC_REPRESENTATION_CONTEXT()REPRESENTATION_CONTEXT('2D SPACE',''))");
                            w.ctx2 = Some(c);
                            c
                        }
                    };
                    let mut ids = Vec::new();
                    for (face, pc) in pcs {
                        let c2 = curve(w, pc, 2)?;
                        let rep = w.add(&format!("DEFINITIONAL_REPRESENTATION('',(#{c2}),#{ctx2})"));
                        ids.push(format!("#{}", w.add(&format!("PCURVE('',#{},#{rep})", surf[face]))));
                    }
                    let kind = if e.seam.is_some() { "SEAM_CURVE" } else { "SURFACE_CURVE" };
                    w.add(&format!("{kind}('',#{c3},({}),.PCURVE_S1.)", ids.join(",")))
                } else {
                    c3
                }
            }
        };
        let id = w.add(&format!("EDGE_CURVE('',#{v0},#{v1},#{geom},.T.)"));
        self.edge.insert(ei, id);
        Ok(id)
    }
}

/// The STEP file of a record's solids.
pub fn write(doc: &Doc, opts: &Options) -> Result<String, String> {
    let mut w = W { out: String::new(), id: 0, ctx2: None };
    let name = doc.name.clone().or_else(|| doc.stem.clone()).unwrap_or_else(|| "Part".to_string());
    if doc.solids.is_empty() {
        return Err("no solids".to_string());
    }
    let tol = doc.solids.iter().map(|s| s.tolerance).fold(0.0f64, f64::max);
    if let Some(s) = doc.solids.iter().find(|s| !(s.tolerance > 0.0) || !s.tolerance.is_finite()) {
        return Err(format!("a tolerance that is not a positive number ({})", s.tolerance));
    }
    let app = w.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')");
    w.add(&format!("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})"));
    let pctx = w.add(&format!("PRODUCT_CONTEXT('',#{app},'mechanical')"));
    let product = w.add(&format!("PRODUCT({0},{0},'',(#{pctx}))", text(&name)));
    w.add(&format!("PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{product}))"));
    let formation = w.add(&format!("PRODUCT_DEFINITION_FORMATION('','',#{product})"));
    let dctx = w.add(&format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')"));
    let definition = w.add(&format!("PRODUCT_DEFINITION('design','',#{formation},#{dctx})"));
    let shape_def = w.add(&format!("PRODUCT_DEFINITION_SHAPE('','',#{definition})"));
    let mm = w.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
    let rad = w.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
    let sr = w.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())");
    let context = |w: &mut W, tol: f64, n: usize| -> Result<usize, String> {
        let unc = w.add(&format!("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({}),#{mm},'distance_accuracy_value','confusion accuracy')", real(tol)?));
        Ok(w.add(&format!(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{sr}))REPRESENTATION_CONTEXT('Context #{n}','3D Context with UNIT and UNCERTAINTY'))"
        )))
    };
    let ctx3 = context(&mut w, tol, 1)?;

    if doc.solids.len() == 1 {
        let item = solid(&mut w, &doc.solids[0], opts).map_err(|e| format!("solid 0: {e}"))?;
        let origin = w.place(&[0.0; 3], &[0.0, 0.0, 1.0], &[1.0, 0.0, 0.0])?;
        let rep = w.add(&format!("ADVANCED_BREP_SHAPE_REPRESENTATION({},(#{origin},#{item}),#{ctx3})", text(&name)));
        w.add(&format!("SHAPE_DEFINITION_REPRESENTATION(#{shape_def},#{rep})"));
    } else {
        // Several bodies: each in its own representation with its own uncertainty, all tied to the part's shape. One
        // uncertainty for the file is the loosest body's, and a reader merges every body's vertices that close
        // (00001129_001: a 0.19 mm body made a 0.1 mm fillet ring of another, written to 6e-6, tear on reading).
        let origin = w.place(&[0.0; 3], &[0.0, 0.0, 1.0], &[1.0, 0.0, 0.0])?;
        let part = w.add(&format!("SHAPE_REPRESENTATION({},(#{origin}),#{ctx3})", text(&name)));
        w.add(&format!("SHAPE_DEFINITION_REPRESENTATION(#{shape_def},#{part})"));
        for (si, s) in doc.solids.iter().enumerate() {
            let ctx = context(&mut w, s.tolerance, si + 2)?;
            let item = solid(&mut w, s, opts).map_err(|e| format!("solid {si}: {e}"))?;
            let rep = w.add(&format!("ADVANCED_BREP_SHAPE_REPRESENTATION({},(#{origin},#{item}),#{ctx})", text(s.name.as_deref().unwrap_or("Body"))));
            w.add(&format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{part},#{rep})"));
        }
    }
    let mut f = String::new();
    f.push_str("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Untessellator B-rep solid'),'2;1');\n");
    let stamp = doc.stamp.as_deref().unwrap_or(&opts.stamp).replace('\'', "");
    let _ = writeln!(f, "FILE_NAME({},'{stamp}',(''),(''),'Untessellator','Untessellator','');", text(&name));
    f.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n");
    f.push_str(&w.out);
    f.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(f)
}

fn solid(w: &mut W, s: &SolidIn, opts: &Options) -> Result<usize, String> {
    if let Some(e) = s.edges.iter().find(|e| e.v0 >= s.points.len() || e.v1 >= s.points.len()) {
        return Err(format!("an edge from vertex {} to {} of {}", e.v0, e.v1, s.points.len()));
    }
    let surf = s.faces.iter().enumerate().map(|(fi, f)| surface(w, &f.params).map_err(|e| format!("face {fi}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    let mixed = s
        .faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            opts.pcurves
                && f.bounds.iter().any(|b| {
                    b.edges.iter().any(|u| {
                        s.edges.get(u.e).is_some_and(|e| e.exact.is_none() && e.seam.is_none() && e.pcurves.iter().any(|p| p.face == fi))
                    })
                })
        })
        .collect();
    let mut so = Solid { s, vtx: HashMap::new(), edge: HashMap::new(), mixed };
    // each face, turned (a void's, facing out of the void) or as it is
    let mut face = |w: &mut W, fi: usize, turn: bool| -> Result<usize, String> {
        let f = s.faces.get(fi).ok_or_else(|| format!("no face {fi}"))?;
        let per = periods(&f.params);
        let mut bounds = Vec::new();
        for b in &f.bounds {
            if let Some(u) = b.edges.iter().find(|u| u.e >= s.edges.len()) {
                return Err(format!("face {fi}: no edge {}", u.e));
            }
            let seams = || b.edges.iter().filter(|u| s.edges[u.e].seam.as_ref().is_some_and(|sm| sm.face == fi));
            let has_seam = seams().next().is_some();
            // the seam is left out where a reader lays the same one itself: an exact line or circle on an analytic
            // surface, joining loops that wind round the period (a band's two circles, as the originals write it).
            // A fitted seam, or any seam on a B-spline, is geometry no reader has without it, and stays. So does
            // one whose leaving out would rejoin a hole across it: a reader puts its own seam through the band's
            // vertices, and one through a hole cuts the hole.
            let analytic = matches!(f.params, ParamsIn::Analytic { .. });
            let fitted_seam = seams().any(|u| !analytic || s.edges[u.e].exact.is_none()) || so.mixed[fi];
            let cuts_hole = |rs: &[Ring]| rs.iter().any(|r| matches!(r, Ring::Edges(u) if winds(u, fi, &s.edges, per) == Some(false)));
            let (rs, split) = match (b.vertex, rings(b, fi, &s.edges)) {
                (Some(v), _) => (vec![Ring::Vertex(v)], false),
                (None, Some(rs)) if !(has_seam && (fitted_seam || cuts_hole(&rs))) => {
                    let split = rs.len() != 1 || has_seam;
                    (rs, split)
                }
                (None, _) => {
                    // the seams stay: written as plain edges, each used twice
                    let live = b.edges.iter().filter(|u| !s.edges[u.e].degenerate).map(|u| (u.e, u.forward)).collect();
                    (vec![Ring::Edges(live)], false)
                }
            };
            for r in rs {
                // a loop rejoined round a removed seam bounds the face from outside where it winds round the
                // period (a band's two circles: both outer, as the originals write it), else it is a hole that
                // crossed the seam; a pole is no outer bound. Without pcurves to tell: outer.
                let outer = match (&r, split) {
                    (_, false) => b.outer,
                    (Ring::Vertex(_), true) => false,
                    (Ring::Edges(uses), true) => winds(uses, fi, &s.edges, per).unwrap_or(true),
                };
                let lp = match r {
                    Ring::Vertex(v) => {
                        let vp = so.vertex(w, v)?;
                        w.add(&format!("VERTEX_LOOP('',#{vp})"))
                    }
                    Ring::Edges(mut uses) => {
                        if turn {
                            uses.reverse();
                            for u in uses.iter_mut() {
                                u.1 = !u.1;
                            }
                        }
                        let mut oes = Vec::new();
                        for (e, fwd) in uses {
                            let ec = so.edge(w, e, &surf, opts)?;
                            oes.push(format!("#{}", w.add(&format!("ORIENTED_EDGE('',*,*,#{ec},{})", if fwd { ".T." } else { ".F." }))));
                        }
                        w.add(&format!("EDGE_LOOP('',({}))", oes.join(",")))
                    }
                };
                let kind = if outer { "FACE_OUTER_BOUND" } else { "FACE_BOUND" };
                bounds.push(format!("#{}", w.add(&format!("{kind}('',#{lp},.T.)"))));
            }
        }
        if bounds.is_empty() {
            return Err(format!("face {fi}: no bounds left"));
        }
        let sense = f.sense != turn;
        Ok(w.add(&format!("ADVANCED_FACE('',({}),#{},{})", bounds.join(","), surf[fi], if sense { ".T." } else { ".F." })))
    };
    let shells: Vec<Vec<usize>> = match &s.shells {
        Some(sh) if !sh.is_empty() => sh.clone(),
        _ => vec![(0..s.faces.len()).collect()],
    };
    let mut ids = Vec::new();
    for (k, sh) in shells.iter().enumerate() {
        let faces = sh.iter().map(|&fi| face(w, fi, k > 0).map(|id| format!("#{id}"))).collect::<Result<Vec<_>, _>>()?;
        ids.push(w.add(&format!("CLOSED_SHELL('',({}))", faces.join(","))));
    }
    let name = text(s.name.as_deref().unwrap_or("Body"));
    Ok(if ids.len() == 1 {
        w.add(&format!("MANIFOLD_SOLID_BREP({name},#{})", ids[0]))
    } else {
        let voids = ids[1..].iter().map(|&c| format!("#{}", w.add(&format!("ORIENTED_CLOSED_SHELL('',*,#{c},.F.)")))).collect::<Vec<_>>();
        w.add(&format!("BREP_WITH_VOIDS({name},#{},({}))", ids[0], voids.join(",")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reals_read_back() {
        for x in [1.0, -0.5, 1e-7, 397.711426019668, 1e21, 0.1 + 0.2, -1.5e-300] {
            let s = real(x).unwrap();
            assert!(s.contains('.'), "{s}");
            let back: f64 = s.replace("E", "e").parse().unwrap();
            assert_eq!(back, x, "{s}");
        }
        assert_eq!(real(0.0).unwrap(), "0.");
        assert_eq!(real(1.0).unwrap(), "1.");
        assert_eq!(real(1e-7).unwrap(), "1.E-7");
    }

    fn doc(json: &str) -> Doc {
        serde_json::from_str(json).unwrap()
    }

    // a cylinder band as OCCT keeps it: two circles joined by a seam used both ways
    #[test]
    fn seam_splits_into_two_loops() {
        let d = doc(r#"{"solids":[{"tolerance":1e-6,"points":[[1,0,0],[1,0,1]],
            "faces":[{"params":{"analytic":{"type":"cylinder","C":[0,0,0],"z":[0,0,1],"x":[1,0,0],"R":1}},"sense":true,
              "bounds":[{"outer":true,"edges":[{"e":0,"forward":true},{"e":2,"forward":true},{"e":1,"forward":false},{"e":2,"forward":false}]}]}],
            "edges":[{"v0":0,"v1":0,"exact":{"circle":{"c":[0,0,0],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":1,"v1":1,"exact":{"circle":{"c":[0,0,1],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":0,"v1":1,"exact":{"line":{"o":[1,0,0],"d":[0,0,1],"len":1}},"seam":{"face":0}}]}]}"#);
        let f = write(&d, &Options::default()).unwrap();
        assert_eq!(f.matches("EDGE_LOOP(").count(), 2, "{f}");
        assert_eq!(f.matches("LINE(").count(), 0);
        assert_eq!(f.matches("FACE_OUTER_BOUND(").count(), 2);
        assert_eq!(f.matches("PCURVE").count(), 0);
    }

    #[test]
    fn fitted_seam_stays() {
        // the same band, its seam a fitted curve (a reader's own seam would not be that curve): one loop, the seam
        // used twice; with pcurves, a SEAM_CURVE of its two
        let d = doc(r#"{"solids":[{"tolerance":1e-6,"points":[[1,0,0],[1,0,1]],
            "faces":[{"params":{"analytic":{"type":"cylinder","C":[0,0,0],"z":[0,0,1],"x":[1,0,0],"R":1}},"sense":true,
              "bounds":[{"outer":true,"edges":[{"e":0,"forward":true},{"e":2,"forward":true},{"e":1,"forward":false},{"e":2,"forward":false}]}]}],
            "edges":[{"v0":0,"v1":0,"exact":{"circle":{"c":[0,0,0],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":1,"v1":1,"exact":{"circle":{"c":[0,0,1],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":0,"v1":1,"curve":{"p":1,"knots":[0,0,1,1],"poles":[[1,0,0],[1,0,1]]},
                      "seam":{"face":0,"pcurves":[{"p":1,"knots":[0,0,1,1],"poles":[[6.283185307179586,0],[6.283185307179586,1]]},
                                                  {"p":1,"knots":[0,0,1,1],"poles":[[0,0],[0,1]]}]}}]}]}"#);
        let f = write(&d, &Options { pcurves: false, ..Options::default() }).unwrap();
        assert_eq!(f.matches("EDGE_LOOP(").count(), 1, "{f}");
        assert_eq!(f.matches("ORIENTED_EDGE(").count(), 4);
        assert_eq!(f.matches("PCURVE").count(), 0);
        let f = write(&d, &Options::default()).unwrap();
        assert_eq!(f.matches("SEAM_CURVE(").count(), 1, "{f}");
        assert_eq!(f.matches("PCURVE(").count(), 2);
        assert_eq!(f.matches("GEOMETRIC_REPRESENTATION_CONTEXT(2)").count(), 1);
    }

    #[test]
    fn exact_seam_stays_beside_written_pcurves() {
        // the band with its top rim fitted (written with its pcurve): a reader would lay the exact seam's pcurves
        // itself, where it likes, beside a pcurve it takes as written; the seam stays, a SEAM_CURVE of its two
        let d = doc(r#"{"solids":[{"tolerance":1e-6,"points":[[1,0,0],[1,0,1]],
            "faces":[{"params":{"analytic":{"type":"cylinder","C":[0,0,0],"z":[0,0,1],"x":[1,0,0],"R":1}},"sense":true,
              "bounds":[{"outer":true,"edges":[{"e":0,"forward":true},{"e":2,"forward":true},{"e":1,"forward":false},{"e":2,"forward":false}]}]}],
            "edges":[{"v0":0,"v1":0,"exact":{"circle":{"c":[0,0,0],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":1,"v1":1,"curve":{"p":1,"knots":[0,0,0.25,0.5,0.75,1,1],"poles":[[1,0,1],[0,1,1],[-1,0,1],[0,-1,1],[1,0,1]]},
                      "pcurves":[{"face":0,"pc":{"p":1,"knots":[0,0,1,1],"poles":[[0,1],[6.283185307179586,1]]}}]},
                     {"v0":0,"v1":1,"exact":{"line":{"o":[1,0,0],"d":[0,0,1],"len":1}},
                      "seam":{"face":0,"pcurves":[{"p":1,"knots":[0,0,1,1],"poles":[[6.283185307179586,0],[6.283185307179586,1]]},
                                                  {"p":1,"knots":[0,0,1,1],"poles":[[0,0],[0,1]]}]}}]}]}"#);
        let f = write(&d, &Options::default()).unwrap();
        assert_eq!(f.matches("EDGE_LOOP(").count(), 1, "{f}");
        assert_eq!(f.matches("SEAM_CURVE(").count(), 1, "{f}");
        assert_eq!(f.matches("LINE(").count(), 1);
        assert_eq!(f.matches("SURFACE_CURVE(").count(), 1);
        // without pcurves a reader lays them all: the seam goes, as for an all-exact band
        let f = write(&d, &Options { pcurves: false, ..Options::default() }).unwrap();
        assert_eq!(f.matches("EDGE_LOOP(").count(), 2, "{f}");
    }

    // a band with a hole across its seam, as OCCT keeps it: one wire c1, s1, ha, s2, c2, s2', hb, s1'. Without the
    // seams: the two circles wind round the cylinder (outer); ha + hb travel 0 round it (a hole)
    #[test]
    fn hole_across_seam_keeps_the_seam() {
        let pc = |u0: f64, u1: f64, v0: f64, v1: f64| format!(r#"{{"face":0,"pc":{{"p":1,"knots":[0,0,1,1],"poles":[[{u0},{v0}],[{u1},{v1}]]}}}}"#);
        let json = format!(
            r#"{{"solids":[{{"tolerance":1e-6,"points":[[1,0,0],[1,0,2],[1,0,0.8],[1,0,1.2]],
            "faces":[{{"params":{{"analytic":{{"type":"cylinder","C":[0,0,0],"z":[0,0,1],"x":[1,0,0],"R":1}}}},"sense":true,
              "bounds":[{{"outer":true,"edges":[{{"e":0,"forward":true}},{{"e":2,"forward":true}},{{"e":4,"forward":true}},{{"e":3,"forward":true}},
                {{"e":1,"forward":false}},{{"e":3,"forward":false}},{{"e":5,"forward":true}},{{"e":2,"forward":false}}]}}]}}],
            "edges":[{{"v0":0,"v1":0,"exact":{{"circle":{{"c":[0,0,0],"n":[0,0,1],"r":1,"x":[1,0,0]}}}},"pcurves":[{c1}]}},
                     {{"v0":1,"v1":1,"exact":{{"circle":{{"c":[0,0,2],"n":[0,0,1],"r":1,"x":[1,0,0]}}}},"pcurves":[{c2}]}},
                     {{"v0":0,"v1":2,"exact":{{"line":{{"o":[1,0,0],"d":[0,0,1],"len":0.8}}}},"seam":{{"face":0}}}},
                     {{"v0":3,"v1":1,"exact":{{"line":{{"o":[1,0,1.2],"d":[0,0,1],"len":0.8}}}},"seam":{{"face":0}}}},
                     {{"v0":2,"v1":3,"curve":{{"p":1,"knots":[0,0,1,1],"poles":[[1,0,0.8],[1,0,1.2]]}},"pcurves":[{ha}]}},
                     {{"v0":3,"v1":2,"curve":{{"p":1,"knots":[0,0,1,1],"poles":[[1,0,1.2],[1,0,0.8]]}},"pcurves":[{hb}]}}]}}]}}"#,
            c1 = pc(0.0, 6.283185307179586, 0.0, 0.0),
            c2 = pc(0.0, 6.283185307179586, 2.0, 2.0),
            ha = pc(6.283185307179586, 6.0, 0.8, 1.2),
            hb = pc(0.283185307179586, 0.0, 1.2, 0.8)
        );
        let f = write(&doc(&json), &Options::default()).unwrap();
        // leaving the seams out would rejoin the hole across them: they stay, one loop as given
        assert_eq!(f.matches("EDGE_LOOP(").count(), 1, "{f}");
        assert_eq!(f.matches("FACE_OUTER_BOUND(").count(), 1, "{f}");
        assert_eq!(f.matches("ORIENTED_EDGE(").count(), 8);
        // the hole's two fitted edges carry their pcurves; the exact circles and the exact seam none
        assert_eq!(f.matches("PCURVE(").count(), 2);
        // the record's own rings, without the seam rule: two outer circles and the hole
        let d = doc(&json);
        let rs = rings(&d.solids[0].faces[0].bounds[0], 0, &d.solids[0].edges).unwrap();
        let per = periods(&d.solids[0].faces[0].params);
        let w: Vec<_> = rs.iter().map(|r| match r { Ring::Edges(u) => winds(u, 0, &d.solids[0].edges, per), Ring::Vertex(_) => None }).collect();
        assert_eq!(w.iter().filter(|x| **x == Some(true)).count(), 2);
        assert_eq!(w.iter().filter(|x| **x == Some(false)).count(), 1);
    }

    // a cone to its apex: base circle, seam, degenerate apex edge, seam back -> the circle and a vertex loop
    #[test]
    fn apex_becomes_vertex_loop() {
        let d = doc(r#"{"solids":[{"tolerance":1e-6,"points":[[1,0,0],[0,0,1]],
            "faces":[{"params":{"analytic":{"type":"cone","C":[0,0,0],"z":[0,0,1],"x":[1,0,0],"R":1,"angle":-0.785398}},"sense":true,
              "bounds":[{"outer":true,"edges":[{"e":0,"forward":true},{"e":2,"forward":true},{"e":1,"forward":true},{"e":2,"forward":false}]}]}],
            "edges":[{"v0":0,"v1":0,"exact":{"circle":{"c":[0,0,0],"n":[0,0,1],"r":1,"x":[1,0,0]}}},
                     {"v0":1,"v1":1,"degenerate":true},
                     {"v0":0,"v1":1,"exact":{"line":{"o":[1,0,0],"d":[-0.7071,0,0.7071]}},"seam":{"face":0}}]}]}"#);
        let f = write(&d, &Options::default()).unwrap();
        assert_eq!(f.matches("VERTEX_LOOP(").count(), 1, "{f}");
        assert_eq!(f.matches("EDGE_LOOP(").count(), 1);
        assert_eq!(f.matches("EDGE_CURVE(").count(), 1);
    }
}
