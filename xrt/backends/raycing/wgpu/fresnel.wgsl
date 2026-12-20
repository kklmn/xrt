// Shared by planar.wgsl and multilayer.wgsl. Complex pairs are packed
// (s.re, s.im, p.re, p.im). One invocation owns one ray and its status.
override workgroup_size_x: u32 = 64u;
override transmit: bool = false;
const ONE = vec2f(1, 0);
const BOTH = vec4f(1, 0, 1, 0);
var<private> status: u32;

struct Result {
    s: vec2f,
    p: vec2f,
    status: u32,
}

fn product(a: vec2f, b: vec2f) -> vec2f {
    return a.x * b + a.y * vec2f(-b.y, b.x);
}

fn mul(a: vec4f, b: vec4f) -> vec4f {
    return a.xxzz * b + a.yyww * b.yxwz * vec4f(-1, 1, -1, 1);
}

fn inverse_pair(d: vec4f) -> vec4f {
    let norm = d.xxzz * d.xxzz + d.yyww * d.yyww;
    if (any(norm < vec4f(1e-30))) {
        status = 1u;
        return vec4f(0);
    }
    return d * vec4f(1, -1, 1, -1) / norm;
}

// Tangential field convention for the layer recursion. For the bulk
// material convention the caller also scales t.p by n_left/n_right.
struct Interface {
    r: vec4f,
    t: vec4f,
    back: vec4f,
}

fn fresnel(ql: vec2f, qr: vec2f, dl: vec2f, dr: vec2f,
           q2_difference: vec2f) -> Interface {
    // d = n - 1. Rationalize ql - qr when the two waves nearly match.
    let sum = ql + qr;
    var diff = ql - qr;
    if (dot(diff, diff) < 0.25 * dot(sum, sum)) {
        diff = product(q2_difference, vec2f(sum.x, -sum.y)) / dot(sum, sum);
    }
    let left2 = ONE + product(dl, 2.0 * ONE + dl);
    let right2 = ONE + product(dr, 2.0 * ONE + dr);
    let contrast = product(dr - dl, 2.0 * ONE + dl + dr);
    let a = vec4f(ql, product(ql, right2));
    let b = vec4f(qr, product(qr, left2));
    let inv = inverse_pair(a + b);
    let num = vec4f(diff, product(diff, left2) + product(ql, contrast));
    let r = mul(num, inv);
    var t: vec4f;
    var back: vec4f;
    if (transmit) {
        // Avoid cancellation of 1 +/- r at grazing incidence, but keep
        // small corrections to unity in weakly reflecting, repeated pairs.
        t = select(BOTH + r, mul(2.0 * a, inv), r.xxzz < vec4f(-0.5));
        back = select(BOTH - r, mul(2.0 * b, inv), r.xxzz > vec4f(0.5));
    }
    return Interface(r, t, back);
}
