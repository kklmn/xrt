// Per ray: (Q, 8 k^2), Qt, Qb, Qs, then n-1 for top, bottom and substrate.
// Fixed stacks append two layer phases. Transmission appends substrate
// round-trip and one-way phases (including the graded one-way film phase).
override fixed_width: bool = false;
@group(0) @binding(0) var<storage, read> rays: array<vec2f>;
// Row zero holds interface and substrate mean square roughness in Å^2.
@group(0) @binding(1) var<storage, read> widths: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> results: array<Result>;

struct Stack {
    r: vec4f,
    t: vec4f,
}

fn roughness(a: vec2f, b: vec2f, variance: f32) -> vec2f {
    let z = (-0.5 * variance) * product(a, b);
    if (z.x > 88.0) {
        status = 2u;
        return vec2f(0);
    }
    return exp(z.x) * vec2f(cos(z.y), sin(z.y));
}

fn boundary(a: vec2f, b: vec2f, da: vec2f, db: vec2f,
            k28: f32, rough: vec2f) -> Interface {
    // Multilayer uses Q^2 = Q_vac^2 + 8 k^2 (n-1).
    let face = fresnel(a, b, da, db, k28 * (da - db));
    return Interface(mul(face.r, rough.xyxy), mul(face.t, rough.xyxy),
                     mul(face.back, rough.xyxy));
}

fn layer(stack: Stack, r: vec4f, t: vec4f, propagation: vec3f) -> Stack {
    let phase = propagation.xyxy;
    let back = mul(stack.r, mul(phase, phase));
    let inv = inverse_pair(BOTH + mul(r, back));
    var forward = vec4f(0);
    if (transmit) {
        // Only the round trip needs the graded layer's phase here.
        let step = select(BOTH * propagation.z, phase, fixed_width);
        forward = mul(mul(t, stack.t), mul(step, inv));
    }
    return Stack(mul(r + back, inv), forward);
}

fn phase_for(q: vec2f, width: f32) -> vec3f {
    if (fixed_width) {
        return vec3f(q, 1);
    }
    let a = q * (0.5 * width);
    return exp(-a.y) * vec3f(cos(a.x), sin(a.x), 1);
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) {
        return;
    }
    let stride = select(7u, 9u, fixed_width);
    let base = id.x * (stride + select(0u, 2u, transmit));
    let q = vec2f(rays[base].x, 0);
    let k28 = rays[base].y;
    let qt = rays[base + 1u];
    let qb = rays[base + 2u];
    let qs = rays[base + 3u];
    let dt = rays[base + 4u];
    let db = rays[base + 5u];
    let ds = rays[base + 6u];
    let rms2 = widths[0];
    let vt = boundary(q, qt, vec2f(0), dt, k28, roughness(q, qt, rms2.x));
    let tb = boundary(qt, qb, dt, db, k28, roughness(qt, qb, rms2.x));
    let rough_bs = roughness(qb, qs, rms2.y);
    let bs = boundary(qb, qs, db, ds, k28, rough_bs);
    var stack = Stack(bs.r, vec4f(0));
    if (transmit) {
        // The reference uses the same roughness factor on both substrate faces.
        let sv = boundary(qs, q, ds, vec2f(0), k28, rough_bs);
        let rear = Stack(mul(sv.r, rays[base + stride].xyxy),
                         mul(sv.t, rays[base + stride + 1u].xyxy));
        stack = layer(rear, bs.r, bs.t, vec3f(1, 0, 1));
    }
    var top = qt;
    var bottom = qb;
    if (fixed_width) {
        top = rays[base + 7u];
        bottom = rays[base + 8u];
    }
    for (var i = arrayLength(&widths) - 1u; i > 0u; i--) {
        let width = widths[i];
        let r_top = select(-tb.r, vt.r, i == 1u);
        let t_top = select(tb.back, vt.t, i == 1u);
        stack = layer(stack, tb.r, tb.t, phase_for(bottom, width.y));
        stack = layer(stack, r_top, t_top, phase_for(top, width.x));
    }
    let out = select(stack.r, stack.t, transmit);
    results[id.x] = Result(out.xy, out.zw, status);
}
