// One invocation per ray. Complex pairs are (s.re, s.im, p.re, p.im).
// Input stride is 4 vec4f for reflection, 10 for transmission:
//   0: top and bottom Q (or exp(i Q d/2) when fixed_width)
//   1..3: r_bs, r_tb, r_vt
//   4..7: t_bs, t_tb, t_bt, t_vt
//   8..9: r_sv * phase_s^2, t_sv * phase_s (substrate phase in FP64).
// For graded stacks the last field includes the one-way film phase too.
// v = vacuum, t = top, b = bottom, s = substrate.
override workgroup_size_x: u32 = 64u;
override transmit: bool = false;
override fixed_width: bool = false;

struct Result {
    s: vec2f,
    p: vec2f,
    status: u32,
}
@group(0) @binding(0) var<storage, read> rays: array<vec4f>;
@group(0) @binding(1) var<storage, read> widths: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> results: array<Result>;

struct Stack {
    r: vec4f,
    t: vec4f,
    status: u32,
}

fn mul(a: vec4f, b: vec4f) -> vec4f {
    return a.xxzz * b + a.yyww * b.yxwz * vec4f(-1, 1, -1, 1);
}

fn layer(stack: Stack, r: vec4f, t: vec4f, propagation: vec3f) -> Stack {
    let phase = propagation.xyxy;
    let back = mul(stack.r, mul(phase, phase));
    let d = vec4f(1, 0, 1, 0) + mul(r, back);
    let norm = d.xxzz * d.xxzz + d.yyww * d.yyww;
    if (any(norm < vec4f(1e-30))) {
        return Stack(vec4f(0), vec4f(0), 1u);
    }
    let inverse = d * vec4f(1, -1, 1, -1) / norm;
    var forward = vec4f(0);
    if (transmit) {
        // Only the round trip needs the graded layer's phase here.
        let step = select(vec4f(1, 0, 1, 0) * propagation.z, phase, fixed_width);
        forward = mul(mul(t, stack.t), mul(step, inverse));
    }
    return Stack(mul(r + back, inverse), forward, stack.status);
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
    let base = id.x * select(4u, 10u, transmit);
    let q = rays[base];
    let r_bs = rays[base + 1u];
    let r_tb = rays[base + 2u];
    let r_vt = rays[base + 3u];
    var stack = Stack(r_bs, vec4f(0), 0u);
    var t_tb: vec4f;
    var t_bt: vec4f;
    var t_vt: vec4f;
    if (transmit) {
        let rear = Stack(rays[base + 8u], rays[base + 9u], 0u);
        stack = layer(rear, r_bs, rays[base + 4u], vec3f(1, 0, 1));
        t_tb = rays[base + 5u];
        t_bt = rays[base + 6u];
        t_vt = rays[base + 7u];
    }
    for (var i = arrayLength(&widths); i > 0u; i--) {
        let width = widths[i - 1u];
        let r_top = select(-r_tb, r_vt, i == 1u);
        let t_top = select(t_bt, t_vt, i == 1u);
        stack = layer(stack, r_tb, t_tb, phase_for(q.zw, width.y));
        stack = layer(stack, r_top, t_top, phase_for(q.xy, width.x));
    }
    let out = select(stack.r, stack.t, transmit);
    results[id.x] = Result(out.xy, out.zw, stack.status);
}
