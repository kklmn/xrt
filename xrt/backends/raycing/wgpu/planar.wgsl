// Single interface, thin film or direct ray through a parallel plate.
// Per ray: n-1, (cosAlpha, flag or inside cosine), cosBeta^2, then
// film phase data or (rear cosBeta^2, plate propagation).
override reverse: bool = false;
override film: bool = false;
override plate: bool = false;
@group(0) @binding(0) var<storage, read> rays: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> results: array<Result>;

fn principal_root(z: vec2f) -> vec2f {
    let large = sqrt(0.5 * (length(z) + abs(z.x)));
    if (large == 0.0) {
        return vec2f(0);
    }
    let small = z.y / (2.0 * large);
    if (z.x < 0.0) {
        return vec2f(abs(small), select(large, -large, z.y < 0.0));
    }
    return vec2f(large, small);
}

fn surface(d: vec2f, cosine: f32, beta2: vec2f, rear: bool,
           base: u32) -> vec4f {
    let dl = select(vec2f(0), d, rear);
    let dr = select(d, vec2f(0), rear);
    let nl = ONE + dl;
    let nr = ONE + dr;
    let ql = nl * cosine;
    let qr = product(nr, principal_root(beta2));
    // Snell's law cancels the tangential component in ql^2 - qr^2.
    let delta = product(dl - dr, 2.0 * ONE + d);
    let face = fresnel(ql, qr, dl, dr, delta);
    if (film) {
        // Divide by p2 for growing waves. Near cutoff evaluate
        // (1-r^2)/qr = 4*a*(b/qr)/(a+b)^2 without subtracting two ones.
        let inverted = rays[base + 1u].y > 0.0;
        let p2 = rays[base + 3u].xyxy;
        let step = rays[base + 4u].xyxy;  // (p2 - 1)/qr
        let r2 = mul(face.r, face.r);
        var num = p2 - BOTH;
        var den = select(BOTH - mul(r2, p2), p2 - r2, inverted);
        if (dot(num.xy, num.xy) < 0.25) {
            let a = vec4f(ql, product(ql, product(nr, nr)));
            let slope = vec4f(ONE, product(nl, nl));
            let inv = inverse_pair(a + mul(qr.xyxy, slope));
            let limit = 4.0 * mul(mul(a, inv), mul(slope, inv));
            num = step;
            den = limit + select(-mul(r2, step), step, inverted);
        }
        return mul(mul(face.r, select(-num, num, inverted)), inverse_pair(den));
    }
    if (!transmit) {
        return face.r;
    }
    if (cosine == 0.0) {
        return vec4f(0);
    }
    let flux = sqrt(max(0.0, dot(qr, nl) / cosine)) / length(nl);
    let ratio = product(nl, vec2f(nr.x, -nr.y)) / dot(nr, nr);
    return flux * vec4f(face.t.xy, product(face.t.zw, ratio));
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) {
        return;
    }
    let base = id.x * select(3u, 5u, film || plate);
    let d = rays[base];
    let angles = rays[base + 1u];
    var field = surface(d, angles.x, rays[base + 2u], reverse, base);
    if (plate) {
        let exit_face = surface(d, angles.y, rays[base + 3u], true, base);
        field = mul(mul(field, exit_face), rays[base + 4u].xyxy);
    }
    results[id.x] = Result(field.xy, field.zw, status);
}
