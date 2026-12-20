// Sixth-order linear-strain Takagi-Taupin solver. Units are micrometres.
// Both polarizations share one ray and the FP64-reduced surface phases.
override workgroup_size_x: u32 = 64u;
override laue: bool = false;
override transmitted: bool = false;

struct Ray {
    d0: vec2f,
    cb: vec2f,
    ch: vec2f,
    gradient: f32,
    polarization: f32,
    phases: vec2f,
}
struct Parameters {
    thickness: f32,
    coeff: array<f32, 91>,
}
struct Result {
    s: vec2f,
    p: vec2f,
    status: u32,
}
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
@group(0) @binding(1) var<storage, read> params: Parameters;
@group(0) @binding(2) var<storage, read_write> results: array<Result>;

const one = vec2f(1, 0);
const zero = vec2f(0);
var<private> status: u32;

fn times_i(x: vec2f) -> vec2f {
    return vec2f(-x.y, x.x);
}

fn mul(x: vec2f, y: vec2f) -> vec2f {
    return x.x * y + x.y * times_i(y);
}

fn conj(x: vec2f) -> vec2f {
    return vec2f(x.x, -x.y);
}

fn divide(x: vec2f, y: vec2f) -> vec2f {
    let norm = dot(y, y);
    if (norm < 1e-35) {
        status = 1u;
        return zero;
    }
    return mul(x, conj(y)) / norm;
}

fn csqrt(x: vec2f) -> vec2f {
    // Form the smaller component by division to retain weak absorption.
    let large = sqrt(0.5 * (length(x) + abs(x.x)));
    if (large == 0.0) {
        return zero;
    }
    let small = x.y / (2.0 * large);
    return select(vec2f(large, small),
                  vec2f(abs(small), select(large, -large, x.y < 0.0)), x.x < 0.0);
}

fn cexp(x: vec2f) -> vec2f {
    if (x.x > 88.0) {
        status = 2u;
        return zero;
    }
    return exp(x.x) * vec2f(cos(x.y), sin(x.y));
}

fn clog(x: vec2f) -> vec2f {
    let mag = length(x);
    if (mag == 0.0) {
        status = 1u;
        return zero;
    }
    return vec2f(log(mag), atan2(x.y, x.x));
}

struct Fields {
    u: vec2f, // forward
    v: vec2f, // diffracted
}

struct Modes {
    w: vec2f,
    plus: vec2f,
    r: vec2f,
    s: vec2f,
    a: vec2f,
    b: vec2f,
}

// materials/pytte_reduced.py packs six mode polynomials of lengths 1..6
// then two sets of five phase polynomials of lengths 3,5,7,9,11.
fn poly(offset: i32, size: i32, x: vec2f) -> vec2f {
    var p = vec2f(params.coeff[offset + size - 1], 0);
    for (var j = size - 2; j >= 0; j--) {
        p = mul(x, p) + vec2f(params.coeff[offset + j], 0);
    }
    return p;
}

fn mode(m: vec2f, z: vec2f) -> vec2f {
    var p = zero;
    for (var n = 6; n > 0; n--) {
        p = poly(n*(n-1)/2, n, m) + mul(z, p);
    }
    return one + mul(z, p);
}

fn correction(offset: i32, shift: vec2f, t: vec2f) -> vec2f {
    var p = zero;
    for (var n = 5; n > 0; n--) {
        p = poly(offset + n*n - 1, 2*n + 1, shift) + mul(t, p);
    }
    return -mul(t, p);
}

fn endpoint(d: vec2f, g: f32, B: vec2f, C: vec2f, sheet: f32) -> Modes {
    let w2 = mul(d, d) + C;
    let w = sheet * csqrt(w2);
    let m = divide(d, w);
    let z = divide(vec2f(0, g), w2);
    // (d+w)(d-w) = -C. Avoid subtracting close values far from resonance.
    let positive = m.x >= 0.0;
    let large = select(d-w, d+w, positive);
    let small = divide(-C, large);
    let plus = select(small, large, positive);
    let minus = select(large, small, positive);
    let inv = divide(one, mul(w, plus));
    let shift = -mul(C, inv);
    let t = -g * times_i(inv);
    let r = -0.5 * mul(divide(plus, B), mode(m, z));
    let s = -0.5 * mul(divide(minus, B), mode(-m, z));
    return Modes(w, plus, r, s, correction(21, shift, t), correction(56, shift, t));
}

// Evaluate d*w/(4g) using the reduced real part of d^2/(4g).
fn split_phase(d: vec2f, w: vec2f, C: vec2f, g: f32, base: f32) -> vec2f {
    let sheet = select(1.0, -1.0, dot(d, w) < 0.0);
    let square = vec2f(base, d.x*d.y/(2*g));
    return sheet * (square + mul(C, divide(d, d + sheet*w))/(4*g));
}

fn wing(y: Fields, d1: vec2f, d2: vec2f, g: f32, B: vec2f, H: vec2f,
        phases: vec2f) -> Fields {
    let sheet = select(1.0, -1.0, d1.x < 0.0 && d2.x < 0.0);
    let C = -4 * mul(B, H);
    let first = endpoint(d1, g, B, C, sheet);
    let last = endpoint(d2, g, B, C, sheet);
    let lp = clog(divide(last.plus, first.plus));
    let integral = split_phase(d2, last.w, C, g, phases.y)
                 - split_phase(d1, first.w, C, g, phases.x) + mul(C, lp)/(4*g);
    let phase = times_i(integral) - 0.5*lp;
    let a = phase + (last.a - first.a);
    let b = -phase + (last.b - first.b);
    var scale = vec2f(-max(a.x, b.x), 0);
    if (laue) {
        scale = -0.5 * clog(divide(last.w, first.w));
    }
    let f = mul(mul(first.s, y.u) - y.v, cexp(scale + a));
    let h = mul(y.v - mul(first.r, y.u), cexp(scale + b));
    let u = f + h;
    let v = mul(last.r, f) + mul(last.s, h);
    if (laue) {
        return Fields(divide(u, first.s - first.r), divide(v, first.s - first.r));
    }
    return Fields(one, divide(v, u));
}

// f0 = cosh(sqrt(q)), f1 = sinh(sqrt(q))/sqrt(q), f(j+1) = f'(j)/j.
fn functions(q: vec2f) -> array<vec2f, 11> {
    let root = csqrt(q);
    let scale = select(max(0.0, root.x - 4.0), 0.0, laue) * one;
    let ep = cexp(root - scale);
    let em = cexp(-root - scale);
    let c = 0.5*(ep + em);
    var s: vec2f;
    if (dot(q, q) < 1e-6) {
        s = one + q/6 + mul(q, q)/120;
    } else {
        s = 0.5 * divide(ep - em, root);
    }
    var f: array<vec2f, 11>;
    f[0] = c;
    if (length(q) >= 121.0) {
        f[1] = s;
        f[2] = 0.5 * divide(c-s, q);
        for (var j = 2; j < 10; j++) {
            let a = f32((4*j-2)*(j-1));
            f[j+1] = divide(f[j-1] - a*f[j], q) / f32(4*j*(j-1));
        }
        return f;
    }

    // Miller recurrence for (2j-1)! f_j. Normalize against both c and s
    // so that a zero of either function does not spoil the correction.
    var a = one;
    var b = zero;
    for (var j = 35; j > 0; j--) {
        if (j <= 10) {
            f[j] = a;
        }
        let prev = a + mul(q, b)/f32(4*j*j-1);
        b = a;
        a = prev;
    }
    var factor = (mul(conj(a), c) + mul(conj(b), s)) / (dot(a, a) + dot(b, b));
    for (var j = 1; j <= 10; j++) {
        f[j] = mul(f[j], factor);
        factor /= f32(2*j*(2*j+1));
    }
    return f;
}

// Transfer through a coupled interval, expanded at its midpoint to order g^6.
fn interval(y: Fields, d: vec2f, g: f32, B: vec2f, H: vec2f, h: f32) -> Fields {
    let a = -0.5*h*times_i(d);
    let b = mul(B, H)*(h*h);
    let k = -0.5*g*h*h;
    let k2 = -k*k;
    let f = functions(b + mul(a, a));
    let b2 = mul(b, b);
    let c = f[0] + k2*mul(b, f[3]/3 + k2*(
        (25*mul(b, f[6]) + 18*f[5])*2/15 + k2*8*(
        980*mul(b2, f[9]) + 1323*mul(b, f[8]) + 405*f[7])/63));
    let t = f[1] + k2*mul(b, 2*f[4] + k2*(
        8*(5*mul(b, f[7]) + 3*f[6]) + k2*16*(
        140*mul(b2, f[10]) + 168*mul(b, f[9]) + 45*f[8])));
    let x = t + k2*(2*f[3] + k2*(
        8*(5*mul(b, f[6]) + 3*f[5]) + k2*16*(
        140*mul(b2, f[9]) + 168*mul(b, f[8]) + 45*f[7])));
    let w = k*times_i(f[2] + k2*(2*(4*mul(b, f[5]) + 3*f[4])
        + k2*8*(35*mul(b2, f[8]) + 48*mul(b, f[7]) + 15*f[6])));
    let at = mul(a, t);
    let u = mul(c+at, y.u) - h*times_i(mul(B, mul(x+w, y.v)));
    let v = mul(c-at, y.v) + h*times_i(mul(H, mul(x-w, y.u)));
    if (laue) {
        return Fields(u, v);
    }
    return Fields(one, divide(v, u));
}

fn propagate(ray: Ray, pol: f32) -> vec2f {
    let B = ray.cb * pol;
    let H = ray.ch * pol;
    let g = ray.gradient;
    let span = select(params.thickness, -params.thickness, laue);
    let sweep = g*span;
    let d1 = select(ray.d0 - sweep*one, ray.d0, laue);
    let d2 = select(ray.d0, ray.d0 + sweep*one, laue);
    let root = sqrt(abs(g));
    var start = 0.0;
    var stop = 1.0;
    var edge = 0.0;
    if (params.thickness*root > sqrt(2.0) && dot(B, B) > 0.0 && dot(H, H) > 0.0) {
        let bh = mul(B, H);
        edge = select(2*sqrt(length(bh)) + 8*root,
                      sqrt(max(0.0, 64*abs(g) + 4*bh.x)), laue);
        let left = clamp((-edge - d1.x)/sweep, 0.0, 1.0);
        let right = clamp((edge - d1.x)/sweep, 0.0, 1.0);
        start = select(min(left, right), 1.0, edge == 0.0);
        stop = select(max(left, right), 1.0, edge == 0.0);
    }

    // Set internal boundaries directly. Reconstructing from a fraction of
    // the full sweep loses significant digits near the exit surface.
    var dl = select(d1, d2, start == 1.0);
    var dr = select(d2, d1, stop == 0.0);
    var before = ray.phases;
    var after = ray.phases;
    if (start > 0.0 && start < 1.0) {
        dl.x = -sign(sweep)*edge;
        before.y = (edge*edge - d1.y*d1.y)/(4*g);
    }
    if (stop > 0.0 && stop < 1.0) {
        dr.x = sign(sweep)*edge;
        after.x = (edge*edge - d1.y*d1.y)/(4*g);
    }
    var y = Fields(one, zero);
    if (start > 0.0) {
        y = wing(y, d1, dl, g, B, H, before);
    }
    if (stop > start) {
        var width = span;
        if (start > 0.0 || stop < 1.0) {
            width = (dr.x - dl.x)/g;
        }
        let n = max(1, i32(ceil(abs(width)*root/sqrt(2.0))));
        let h = width/f32(n);
        for (var i = 0; i < n; i++) {
            let mid = dl + vec2f(g*h*(f32(i) + 0.5), 0);
            y = interval(y, mid, g, B, H, h);
        }
    }
    if (stop < 1.0) {
        y = wing(y, dr, d2, g, B, H, after);
    }
    return select(y.v, y.u, transmitted);
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) {
        return;
    }
    let ray = rays[id.x];
    let s = propagate(ray, 1.0);
    let p = propagate(ray, ray.polarization);
    results[id.x] = Result(s, p, status);
}
