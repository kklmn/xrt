// Reduced laminar reflection. One workgroup owns a ray. All transposes
// are unconjugated in the centered, real Fourier basis.
override workgroup_size_x: u32 = 64u;
override n: u32;
override physical: u32;
override modes: u32;
override workspace: u32;
override compact: bool;
override half_space: bool;
override layer_count: u32;
override first_pol: u32;
override pol_count: u32;

struct Layer {
    land: vec2f,
    groove: vec2f,
    optical_length: f32,
}
struct Ray {
    normal: f32,
    tangent: f32,
    step: f32,
    incident: f32,
    substrate: vec2f,
    layers: array<Layer, 3>,
}
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
// Land mask, auxiliary projection weights, optional TM spectrum, min ratio.
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<storage, read> beta2: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> scratch: array<vec2f>;

// Local layout: increment E, negative inverse, product, projected diagonal,
// 4x4 adjugate and pivot rows/columns. Three more matrices may be off-chip.
var<workgroup> w: array<vec2f, workspace>;
var<workgroup> failed: atomic<u32>;
var<workgroup> pole: atomic<u32>;
var<workgroup> decision: u32;
var<private> lane: u32;
var<private> ray: u32;
var<private> r: Ray;
var<private> nn: u32;
var<private> aux: u32;
var<private> inv: u32;
var<private> tmp: u32;
var<private> proj: u32;
var<private> adj: u32;
var<private> col: u32;
var<private> saved: u32;
var<private> spectrum: u32;

const zero = vec2f(0);
const one = vec2f(1, 0);
const Y = 0u;
const Z = 1u;
const spare = 2u;

fn times_i(x: vec2f) -> vec2f {
    return vec2f(-x.y, x.x);
}

fn mul(x: vec2f, y: vec2f) -> vec2f {
    return x.x*y + x.y*times_i(y);
}

fn divide(x: vec2f, y: vec2f) -> vec2f {
    // Scale the divisor before squaring a small pivot determinant.
    let scale = max(abs(y.x), abs(y.y));
    if (scale < 1e-35) {
        atomicOr(&failed, 1u);
        return zero;
    }
    let d = y / scale;
    return mul(x, vec2f(d.x, -d.y)) / (scale*dot(d, d));
}

fn outgoing(z: vec2f) -> vec2f {
    let large = sqrt(0.5*(length(z) + abs(z.x)));
    if (large == 0.0) { return zero; }
    let small = z.y/(2*large);
    let root = select(vec2f(large, small),
                      vec2f(abs(small), select(large, -large, z.y < 0)), z.x < 0);
    return select(root, -root, root.y < 0);
}

fn read_saved(slot: u32, p: u32) -> vec2f {
    let index = slot*nn + p;
    if (compact) { return scratch[ray*3*nn + index]; }
    return w[saved + index];
}

fn save(slot: u32, p: u32, x: vec2f) {
    let index = slot*nn + p;
    if (compact) {
        scratch[ray*3*nn + index] = x;
    } else {
        w[saved + index] = x;
    }
}

fn sync_saved() {
    if (compact) { storageBarrier(); }
    workgroupBarrier();
}

// Project beta^2, the outgoing substrate root or vacuum beta. The host
// evaluates beta^2 in FP64 for every harmonic before the FP32 conversion.
fn project(squared: bool, chi: vec2f) {
    for (var j = lane; j < modes; j += workgroup_size_x) {
        let b = vec2f(beta2[ray*modes + j], 0);
        w[col+j] = select(outgoing(b + chi), b, squared);
    }
    workgroupBarrier();
    for (var p = lane; p < physical + aux*aux; p += workgroup_size_x) {
        if (p < physical) {
            w[proj+p] = w[col + modes/2 - p];
        } else {
            // Compensate cancellation of signed Fourier terms at grazing angles.
            var sum = zero;
            var correction = zero;
            for (var j = 0u; j < modes; j++) {
                let term = table[nn + j*aux*aux + p - physical]*w[col+j] - correction;
                let total = sum + term;
                correction = (total - sum) - term;
                sum = total;
            }
            w[proj+p] = sum;
        }
    }
    workgroupBarrier();
}

fn entry(i: u32, j: u32) -> vec2f {
    if (i >= physical && j >= physical) {
        return w[proj + (i-physical)*aux + j];
    }
    if (i == j) { return w[proj+i]; }
    return zero;
}

// Cyclic ordering preserves the parity of the 3x3 minor.
fn cofactor(base: u32, i: u32, j: u32) -> vec2f {
    let a = base + ((j+1)&3u)*n;
    let b = base + ((j+2)&3u)*n;
    let c = base + ((j+3)&3u)*n;
    let x = (i+1)&3u;
    let y = (i+2)&3u;
    let z = (i+3)&3u;
    let dx = mul(w[b+y], w[c+z]) - mul(w[b+z], w[c+y]);
    let dy = mul(w[b+z], w[c+x]) - mul(w[b+x], w[c+z]);
    let dz = mul(w[b+x], w[c+y]) - mul(w[b+y], w[c+x]);
    let value = mul(w[a+x], dx) + mul(w[a+y], dy) + mul(w[a+z], dz);
    return select(value, -value, ((i+j)&1u) != 0u);
}

// In-place symmetric sweep from the last four waves to the first.
// Save the four pivot rows before replacing the remaining Schur complement.
fn negative_inverse() {
    for (var end = n; end > 0u; end -= 4u) {
        let k = end-4;
        let pivot = inv + k*n + k;
        let rows = col + 4*n;
        for (var p = lane; p < 16u; p += workgroup_size_x) {
            w[adj+p] = cofactor(pivot, p/4, p%4);
        }
        workgroupBarrier();
        for (var p = lane; p < 4*n; p += workgroup_size_x) {
            w[rows+p] = w[inv + k*n + p];
            let i = p/4;
            let j = p%4;
            var det = zero;
            var value = zero;
            for (var l = 0u; l < 4u; l++) {
                det += mul(w[pivot+l], w[adj+4*l]);
                value += mul(w[inv + i*n + k+l], w[adj+4*l+j]);
            }
            if (i >= k && i < end) { value = -w[adj + 4*(i-k) + j]; }
            w[col+p] = divide(value, det);
        }
        workgroupBarrier();
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let i = p/n;
            let j = p%n;
            if (j >= k && j < end) {
                w[inv+p] = w[col + 4*i + j-k];
            } else if (i >= k && i < end) {
                w[inv+p] = w[col + 4*j + i-k];
            } else {
                var value = w[inv+p];
                for (var l = 0u; l < 4u; l++) {
                    value -= mul(w[col+4*i+l], w[rows+l*n+j]);
                }
                w[inv+p] = value;
            }
        }
        workgroupBarrier();
    }
}

fn dot_entry(a: u32, b: u32, p: u32) -> vec2f {
    var sum = zero;
    for (var k = 0u; k < n; k++) {
        sum += mul(w[a + (p/n)*n + k], w[b + k*n + p%n]);
    }
    return sum;
}

fn product(a: u32, b: u32, dest: u32, factor: f32) {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        w[dest+p] = factor * dot_entry(a, b, p);
    }
    workgroupBarrier();
}

// Shared TM spectral factors for the permittivity inverse.
fn factors(groove: vec2f, delta: vec2f) {
    for (var j = lane; j < modes; j += workgroup_size_x) {
        let chi = groove + delta*table[spectrum + j*(2*n+1)];
        w[col+j] = divide(chi, one+chi);
    }
    workgroupBarrier();
}

fn tm_entry(i: u32, j: u32) -> vec2f {
    var h = entry(i, j);
    for (var k = 0u; k < modes; k++) {
        let base = spectrum + k*(2*n+1) + 1;
        let gi = r.tangent*table[base+i] + r.step*table[base+n+i];
        let gj = r.tangent*table[base+j] + r.step*table[base+n+j];
        h += (gi*gj)*w[col+k];
    }
    return h;
}

// Half-space admittance. The active increment occupies w[0..nn).
fn root_inverse(slot: u32) {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        w[inv+p] = read_saved(slot, p);
    }
    workgroupBarrier();
    negative_inverse();
}

fn advance(slot: u32, keep: bool) {
    product(inv, 0u, tmp, 1.0);
    // Retain the inverse in its lower triangle for the TM update.
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        if (i <= j) {
            let h = 0.5*dot_entry(0u, tmp, p);
            if (i == j) { w[col+i] = h; }
            else { w[inv+p] = h; }
        }
    }
    workgroupBarrier();
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        let h = select(w[inv + min(i,j)*n + max(i,j)], w[col+i], i == j);
        save(slot, p, read_saved(slot, p)+h);
        w[p] = h;
    }
    sync_saved();
    if (keep) {
        for (var p = lane; p < nn; p += workgroup_size_x) {
            if (p/n < p%n) { w[inv+p] = w[inv + (p%n)*n + p/n]; }
        }
        workgroupBarrier();
    }
}

// Z0 = (v W + H/v)/2, W = I for TE and I - zeta*land for TM.
fn start_root(slot: u32, v: vec2f, gain: f32, zeta: vec2f) {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let metric = select(zero, one, p/n == p%n) - zeta*table[p];
        save(slot, p, 0.5*(divide(w[p], v) + mul(v, metric)));
    }
    sync_saved();
    root_inverse(slot);
    let tm = slot == Z;
    if (tm) {
        for (var p = lane; p < nn; p += workgroup_size_x) {
            var sum = zero;
            for (var k = 0u; k < n; k++) {
                sum += w[inv + (p/n)*n + k] * table[k*n + p%n];
            }
            w[tmp+p] = w[inv+p] - mul(zeta, sum);
        }
        workgroupBarrier();
    }
    // C = H Z0^-1 W/(2 gain). Evaluate the explicit diagonal directly
    // to avoid catastrophic cancellation at the mean critical angle.
    let right = select(inv, tmp, tm);
    let upper = select(tmp, inv, tm);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        if (i == j && i < physical) {
            w[col+i] = (-0.5/gain)*dot_entry(0u, right, p);
        } else if (i <= j) {
            var wc: vec2f;
            if (tm) {
                var sum = zero;
                for (var k = 0u; k < n; k++) {
                    sum += table[i*n+k]*w[tmp+k*n+j];
                }
                wc = w[tmp+p] - mul(zeta, sum);
            } else {
                wc = 0.5*(w[inv+p] + w[inv+j*n+i]);
            }
            let metric = select(zero, one, i == j) - zeta*table[p];
            w[upper+p] = (mul(v, metric) + 0.5*mul(mul(v, v), wc))/gain;
        }
    }
    workgroupBarrier();
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        var c = w[upper + min(i,j)*n + max(i,j)];
        if (i == j && i < physical) { c = w[col+i]; }
        let half_x = (0.5*gain)*read_saved(slot, p);
        save(slot, p, half_x+c);
        w[p] = c-half_x;
    }
    sync_saved();
    root_inverse(slot);
    advance(slot, false);
}

fn swap_increment() {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let h = w[p];
        w[p] = read_saved(spare, p);
        save(spare, p, h);
    }
    sync_saved();
}

// Refine the TE inverse for TM by one Newton-Schulz step. Then use
// -B^T(2D-ZB)/2, whose error is quadratic in the residual D-ZB.
fn advance_tm() {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        var sum = zero;
        for (var k = 0u; k < n; k++) {
            sum += mul(read_saved(Z, (p/n)*n+k), w[inv + k*n + p%n]);
        }
        w[tmp+p] = sum;
    }
    workgroupBarrier();
    // Each output row only reads its own row of the old inverse.
    for (var row = 0u; row < n; row += 8u) {
        let size = min(8u, n-row)*n;
        for (var j = lane; j < size; j += workgroup_size_x) {
            let p = row*n+j;
            w[col+j] = 2*w[inv+p] + dot_entry(inv, tmp, p);
        }
        workgroupBarrier();
        for (var j = lane; j < size; j += workgroup_size_x) {
            w[inv+row*n+j] = w[col+j];
        }
        workgroupBarrier();
    }
    product(inv, 0u, tmp, -1.0);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        var sum = 2*w[p];
        for (var k = 0u; k < n; k++) {
            sum -= mul(read_saved(Z, (p/n)*n+k), w[tmp+k*n+p%n]);
        }
        w[inv+p] = sum;
    }
    workgroupBarrier();
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = min(p/n, p%n);
        let j = max(p/n, p%n);
        var sum = zero;
        for (var k = 0u; k < n; k++) {
            sum += mul(w[tmp+k*n+i], w[inv+k*n+j]);
        }
        w[p] = -0.5*sum;
        save(Z, p, read_saved(Z, p) + w[p]);
    }
    sync_saved();
}

fn roots() {
    let chi = r.substrate;
    for (var p = lane; p < nn; p += workgroup_size_x) {
        var h = entry(p/n, p%n) + chi*table[p];
        if (p == 0u) { h.x = r.incident; }
        w[p] = h;
    }
    workgroupBarrier();
    // Bound the slowest projected wave by the Gershgorin disks.
    for (var i = lane; i < n; i += workgroup_size_x) {
        var norm = 0.0;
        var bound = 0.0;
        var low = 1e30;
        for (var j = 0u; j < n; j++) {
            let h = w[i*n+j];
            norm += dot(h, h);
            bound += select(-length(h), length(h), i == j);
        }
        for (var j = i; j < modes; j += n) {
            var diag = vec2f(beta2[ray*modes+j], 0) + chi*table[0];
            if (j == modes/2) { diag.x = r.incident; }
            low = min(low, dot(diag, diag));
        }
        w[inv+i] = vec2f(norm, low);
        w[inv+n+i] = vec2f(bound, 0);
    }
    workgroupBarrier();
    var norm2 = 0.0;
    var low = 1e30;
    var bound = 1e30;
    for (var i = 0u; i < n; i++) {
        norm2 += w[inv+i].x;
        low = min(low, w[inv+i].y);
        bound = min(bound, w[inv+n+i].x);
    }
    if (bound > 0) { low = max(low, bound*bound); }
    var ratio = table[arrayLength(&table)-1];
    if (low > 0) { ratio = max(ratio, pow(0.5*norm2/low, 1.0/3.0)); }
    let gain = sqrt(2*sqrt(2*ratio)/(1+ratio));
    let v = vec2f(sqrt(sqrt(norm2)/(2*ratio)));
    start_root(Y, v, gain, zero);

    let tm = first_pol + pol_count == 2u;
    if (tm) {
        for (var p = lane; p < nn; p += workgroup_size_x) {
            save(spare, p, w[p]);
        }
        sync_saved();
        factors(zero, chi);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            if (p == 0u) {
                // Separate the linear term so the FP64 incident diagonal
                // survives the TM projection as well as the TE projection.
                var tail = zero;
                for (var k = 0u; k < modes; k++) {
                    let base = spectrum+k*(2*n+1);
                    let u = table[base+1];
                    tail += (u*u*table[base])*w[col+k];
                }
                w[0] = vec2f(r.incident, chi.y*table[0])
                     - (r.normal*r.normal*table[0])*chi
                     - (r.tangent*r.tangent)*mul(chi, tail);
            } else {
                w[p] = tm_entry(p/n, p%n);
            }
        }
        workgroupBarrier();
        start_root(Z, v, gain, divide(chi, one+chi));
    }
    for (var iter = 0u; iter < 2u; iter++) {
        if (tm) { swap_increment(); }
        root_inverse(Y);
        advance(Y, tm);
        if (tm) {
            swap_increment();
            advance_tm();
        }
    }
}

// Finite layers. Y holds the load below the layer and spare holds A.
// E = -i M Q tan(x Q / 2), A = i M Q cot(x Q).
fn propagate(layer: Layer, tm: bool) {
    let delta = layer.land - layer.groove;
    var diagonal = one;
    var offset = zero;
    if (tm) {
        diagonal = divide(one, one+layer.groove);
        offset = divide(one, one+layer.land) - diagonal;
        factors(layer.groove, delta);
    }
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        if (tm) {
            w[p] = tm_entry(i, j);
            w[inv+p] = select(zero, diagonal, i == j) + offset*table[p];
        } else {
            w[p] = entry(i, j) + select(zero, layer.groove, i == j) + delta*table[p];
        }
    }
    workgroupBarrier();
    // TE has Q^2 = H. TM uses Q^2 = M^-1 H.
    if (tm) {
        negative_inverse();
        product(inv, 0u, tmp, -1.0);
    }
    let q2 = select(0u, tmp, tm);
    for (var i = lane; i < n; i += workgroup_size_x) {
        var sum = 0.0;
        for (var j = 0u; j < n; j++) { sum += length(w[q2+i*n+j]); }
        w[col+i] = vec2f(sum, 0);
    }
    workgroupBarrier();
    if (lane == 0u) {
        var norm = 0.0;
        for (var i = 0u; i < n; i++) { norm = max(norm, w[col+i].x); }
        decision = u32(ceil(log2(max(1.0, 4*layer.optical_length*sqrt(norm)))));
    }
    let steps = workgroupUniformLoad(&decision);
    let x = ldexp(layer.optical_length, -i32(steps));
    let xx = x*x;
    product(0u, q2, inv, 1.0);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let metric = select(zero, diagonal, p/n == p%n) + offset*table[p];
        let h3 = dot_entry(inv, q2, p);
        let a = times_i(metric - xx*(w[p]/3 + xx*(w[inv+p]/45 + (xx*2/945)*h3)))/x;
        save(spare, p, a);
        let e = (-0.5*x)*times_i(w[p] + xx*(w[inv+p]/12 + (xx/120)*h3));
        // Keep Q^2 intact until the product completes.
        w[select(tmp, 0u, tm)+p] = e;
    }
    sync_saved();
    if (!tm) {
        for (var p = lane; p < nn; p += workgroup_size_x) { w[p] = w[tmp+p]; }
        workgroupBarrier();
    }

    var repeats = 1u;
    for (var step = 0u; step < steps+repeats; step++) {
        let matching = step >= steps;
        for (var p = lane; p < nn; p += workgroup_size_x) {
            w[inv+p] = read_saved(spare, p);
            if (matching) {
                let load = read_saved(Y, p);
                w[inv+p] += load;
                w[p] += load;
            }
        }
        if (lane == 0u) { atomicStore(&pole, 0u); }
        workgroupBarrier();
        negative_inverse();
        product(inv, 0u, tmp, 1.0);
        if (!matching) {
            // Test every doubling. Near a cotangent pole, match the
            // current thin layer repeatedly instead of forming a large A.
            for (var p = lane; p < nn; p += workgroup_size_x) {
                let v = w[tmp+p];
                if (dot(v, v) > 576.0) { atomicOr(&pole, 1u); }
            }
            workgroupBarrier();
            if (lane == 0u) { decision = atomicLoad(&pole); }
            if (workgroupUniformLoad(&decision) != 0u) {
                if (steps-step > 6u) {
                    atomicOr(&failed, 2u);
                    return;
                }
                repeats = 1u << (steps-step);
                step = steps-1;
                continue;
            }
        }
        product(0u, tmp, inv, 1.0);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let value = 2*w[p] + 0.5*(w[inv+p] + w[inv+(p%n)*n+p/n]);
            if (matching) {
                let load = read_saved(Y, p);
                w[p] -= load;
                save(Y, p, value-load);
            } else {
                w[p] = value;
                save(spare, p, 0.5*(read_saved(spare, p)+value));
            }
        }
        sync_saved();
    }
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) index: u32) {
    lane = index;
    ray = group.x;
    if (lane == 0u) { atomicStore(&failed, 0u); }
    workgroupBarrier();
    r = rays[ray];
    nn = n*n;
    aux = n-physical;
    inv = nn;
    tmp = 2*nn;
    proj = 3*nn;
    adj = proj + physical + aux*aux;
    col = adj + 16;
    saved = col + max(8*n, modes);
    spectrum = nn + modes*aux*aux;
    let stride = physical*pol_count + 1;
    if (half_space) {
        project(true, zero);
        roots();
    }
    for (var pol = 0u; pol < pol_count; pol++) {
        let tm = first_pol+pol == 1u;
        if (half_space) {
            if (tm) {
                for (var p = lane; p < nn; p += workgroup_size_x) {
                    save(Y, p, read_saved(Z, p));
                }
                sync_saved();
            }
        } else {
            project(false, r.substrate);
            for (var p = lane; p < nn; p += workgroup_size_x) {
                var base = entry(p/n, p%n);
                if (tm) { base = divide(base, one+r.substrate); }
                save(Y, p, base);
            }
            sync_saved();
        }
        if (layer_count > 0u) {
            project(true, zero);
            for (var j = 0u; j < layer_count; j++) {
                propagate(r.layers[j], tm);
            }
        }
        // Match to vacuum. The host gathers the requested physical orders.
        project(false, zero);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            w[inv+p] = read_saved(Y, p) + entry(p/n, p%n);
        }
        workgroupBarrier();
        negative_inverse();
        for (var i = lane; i < physical; i += workgroup_size_x) {
            output[ray*stride + pol*physical + i] =
                (-2*r.normal)*w[inv+i*n] - select(zero, one, i == 0u);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        output[ray*stride + stride-1] = vec2f(f32(atomicLoad(&failed)), 0);
    }
}
