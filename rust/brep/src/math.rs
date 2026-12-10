//! Small vectors.

pub type V3 = [f64; 3];
pub type V2 = [f64; 2];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}
#[inline]
pub fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        a
    }
}
#[inline]
pub fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
/// a + s b + t c
#[inline]
pub fn comb(a: V3, s: f64, b: V3, t: f64, c: V3) -> V3 {
    [a[0] + s * b[0] + t * c[0], a[1] + s * b[1] + t * c[1], a[2] + s * b[2] + t * c[2]]
}
pub fn finite(a: V3) -> bool {
    a.iter().all(|x| x.is_finite())
}
/// The 2x2 solve of [a b; b c] x = r, None when singular.
pub fn solve2(a: f64, b: f64, c: f64, r: V2) -> Option<V2> {
    let det = a * c - b * b;
    if !(det.abs() > 1e-300) {
        return None;
    }
    Some([(c * r[0] - b * r[1]) / det, (a * r[1] - b * r[0]) / det])
}
