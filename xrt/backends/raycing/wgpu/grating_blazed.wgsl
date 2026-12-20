// Reduced blazed C-method, one workgroup per ray. Interchange the block
// rows of the balanced operator Z with J. M = J Z is complex symmetric.
// Keep its lower triangle and use J Z^-1 = J M^-1 J in each Newton step.
override workgroup_size_x: u32 = 64u;
override n: u32;
override workspace: u32;
override compact: bool;
override coated: bool;
override orders: u32;
override first_pol: u32;
override pol_count: u32;

struct Medium {
    substrate: vec2f,
    film: vec2f,
    optical_length: f32,
}
@group(0) @binding(0) var<storage, read> media: array<Medium>;
// C, B, B times slope, slope, norm(C), rotation, trace and correction limits.
@group(0) @binding(1) var<storage, read> table: array<f32>;
// X and vacuum beta squared, then incident and outgoing facet projections.
@group(0) @binding(2) var<storage, read> diagonal: array<vec2f>;
@group(0) @binding(3) var<storage, read> weights: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> output: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> scratch: array<vec2f>;

var<workgroup> w: array<vec2f, workspace>;
var<workgroup> failed: atomic<u32>;
var<workgroup> decision: u32;
var<private> lane: u32;
var<private> ray: u32;
var<private> nn: u32;
var<private> size: u32;
var<private> packed: u32;
var<private> top: u32;
var<private> sub: u32;
var<private> saved: u32;
var<private> rotation: vec2f;

const zero = vec2f(0);
const one = vec2f(1, 0);
fn mul(x: vec2f, y: vec2f) -> vec2f {
    return x.x*y + x.y*vec2f(-y.y, y.x);
}

fn divide(x: vec2f, y: vec2f) -> vec2f {
    let scale = max(abs(y.x), abs(y.y));
    if (scale < 1e-35) {
        atomicOr(&failed, 1u);
        return zero;
    }
    let d = y / scale;
    return mul(x, vec2f(d.x, -d.y)) / (scale*dot(d, d));
}

// The two admittances always reside in storage. In the compact layout,
// the previous iterate and later the boundary system follow them there.
fn read_saved(p: u32) -> vec2f {
    if (compact) { return scratch[sub+nn+p]; }
    return w[saved+p];
}

fn save(p: u32, x: vec2f) {
    if (compact) {
        scratch[sub+nn+p] = x;
    } else {
        w[saved+p] = x;
    }
}

fn sync_saved() {
    if (compact) { storageBarrier(); }
    workgroupBarrier();
}

fn index(i: u32, j: u32) -> u32 {
    let row = max(i,j);
    return row*(row+1)/2 + min(i,j);
}

// Pair a short triangular row with a long one.
fn entry(p: u32) -> vec2u {
    let i = p/(size+1);
    let j = p%(size+1);
    return select(vec2u(size-1-i, size-j), vec2u(i,j), j <= i);
}

fn cofactor(base: u32, i: u32, j: u32) -> vec2f {
    let a = base + ((j+1)&3u)*size;
    let b = base + ((j+2)&3u)*size;
    let c = base + ((j+3)&3u)*size;
    let x = (i+1)&3u;
    let y = (i+2)&3u;
    let z = (i+3)&3u;
    let dx = mul(w[b+y], w[c+z]) - mul(w[b+z], w[c+y]);
    let dy = mul(w[b+z], w[c+x]) - mul(w[b+x], w[c+z]);
    let dz = mul(w[b+x], w[c+y]) - mul(w[b+y], w[c+x]);
    let value = mul(w[a+x], dx) + mul(w[a+y], dy) + mul(w[a+z], dz);
    return select(value, -value, ((i+j)&1u) != 0u);
}

// Sweep four waves at a time from the last quartet down. A full sweep
// gives -M^-1. A half sweep extracts the outgoing surface admittance.
fn sweep(stop: u32) {
    let rows = packed;
    let columns = rows+4*size;
    let adj = columns+4*size;
    for (var end = 2*n; end > stop; end -= 4) {
        let k = end-4;
        for (var p = lane; p < 4*size; p += workgroup_size_x) {
            w[rows+p] = w[index(k+p/size, p%size)];
        }
        workgroupBarrier();
        for (var p = lane; p < 16; p += workgroup_size_x) {
            w[adj+p] = cofactor(rows+k, p/4, p%4);
        }
        workgroupBarrier();
        for (var p = lane; p < 4*size; p += workgroup_size_x) {
            let i = p/4;
            let j = p%4;
            var det = zero;
            var value = zero;
            for (var l = 0u; l < 4; l++) {
                det += mul(w[rows+k+l], w[adj+4*l]);
                value += mul(w[rows+l*size+i], w[adj+4*l+j]);
            }
            if (i >= k && i < end) { value = -w[adj+4*(i-k)+j]; }
            w[columns+p] = divide(value, det);
        }
        workgroupBarrier();
        for (var p = lane; p < packed; p += workgroup_size_x) {
            let ij = entry(p);
            let i = ij.x;
            let j = ij.y;
            let pos = index(i,j);
            if (j >= k && j < end) {
                w[pos] = w[columns+4*i+j-k];
            } else if (i >= k && i < end) {
                w[pos] = w[columns+4*j+i-k];
            } else {
                var value = w[pos];
                for (var l = 0u; l < 4; l++) {
                    value -= mul(w[columns+4*i+l], w[rows+l*size+j]);
                }
                w[pos] = value;
            }
        }
        workgroupBarrier();
    }
}

// Frobenius norm, optionally of the scaled Newton correction.
fn norm(correction: bool, gain: f32) -> f32 {
    for (var i = lane; i < size; i += workgroup_size_x) {
        var sum = 0.0;
        for (var j = 0u; j < size; j++) {
            let p = index(i,j);
            var value = w[p];
            if (correction) { value -= gain*read_saved(p); }
            sum += dot(value, value);
        }
        w[packed+i] = vec2f(sum, 0);
    }
    workgroupBarrier();
    var sum = 0.0;
    for (var i = 0u; i < size; i++) { sum += w[packed+i].x; }
    // The next step may immediately overwrite the previous iterate.
    if (correction && compact) { storageBarrier(); }
    workgroupBarrier();
    return sqrt(sum);
}

fn operator_matrix(chi: vec2f, factor: vec2f) -> f32 {
    // Form D = epsilon I - X^2 + X (B slope) X in grazing coordinates.
    for (var i = lane; i < n; i += workgroup_size_x) {
        let xi = diagonal[ray*n+i];
        var sum = 0.0;
        for (var j = 0u; j < n; j++) {
            var d = one*(xi.x*table[2*nn+i*n+j]*diagonal[ray*n+j].x);
            if (i == j) { d += chi + one*xi.y; }
            if (i >= j) { w[index(i,j)] = d; }
            sum += dot(d,d);
        }
        w[packed+i] = vec2f(sum, 0);
    }
    workgroupBarrier();
    var sum = 0.0;
    for (var i = 0u; i < n; i++) { sum += w[packed+i].x; }
    let scale = sqrt(sqrt(sum)/table[4*nn]);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        w[index(n+i,j)] = factor*(table[nn+p]*diagonal[ray*n+j].x);
        if (i >= j) {
            w[index(i,j)] = divide(mul(factor, w[index(i,j)]), one*scale);
            w[index(n+i,n+j)] = factor*(scale*table[p]);
        }
    }
    workgroupBarrier();
    return scale;
}

// The diagonal Schur complement avoids subtracting two large slope
// contributions at cutoff. An exact zero marks only this ray for retry.
fn first_inverse(chi: vec2f, scale: f32) {
    for (var i = lane; i < n; i += workgroup_size_x) {
        let beta2 = chi + one*diagonal[ray*n+i].y;
        // The norm squares the reciprocal. Reject a pole before it can
        // overflow that sum, without relying on NaN or infinity in WGSL.
        if (max(abs(beta2.x), abs(beta2.y)) < 1e-18) {
            atomicOr(&failed, 1u);
            w[packed+i] = zero;
        } else {
            w[packed+i] = divide(one, beta2);
        }
    }
    workgroupBarrier();
    let slope = 3*nn;
    for (var p = lane; p < packed; p += workgroup_size_x) {
        let ij = entry(p);
        let i = ij.x;
        let j = ij.y;
        var value = zero;
        if (i < n) {
            if (i == j) { value = scale*w[packed+i]; }
        } else if (j < n) {
            value = -table[slope+(i-n)*n+j]*diagonal[ray*n+j].x*w[packed+j];
        } else {
            for (var k = 0u; k < n; k++) {
                value += table[slope+(i-n)*n+k]*table[slope+(j-n)*n+k]*w[packed+k];
            }
            value = divide(mul(one+chi, value) + select(zero, one, i == j), one*scale);
        }
        w[index(i,j)] = mul(vec2f(-rotation.x, rotation.y), value);
    }
    workgroupBarrier();
}

fn remember() {
    for (var p = lane; p < packed; p += workgroup_size_x) {
        save(p, w[p]);
    }
    sync_saved();
}

// Combine the saved matrix and J M^-1 J. Each lane owns both members
// of a permutation pair, including the diagonal fixed points of J.
fn combine(old_factor: f32, inverse_factor: f32, keep_inverse: bool) {
    for (var p = lane; p < packed; p += workgroup_size_x) {
        let ij = entry(p);
        let u = index(ij.x, ij.y);
        let v = index((ij.x+n)%size, (ij.y+n)%size);
        if (u > v) { continue; }
        let inv_u = -w[v];
        let inv_v = -w[u];
        let old_u = read_saved(u);
        let old_v = read_saved(v);
        w[u] = old_factor*old_u + inverse_factor*inv_u;
        w[v] = old_factor*old_v + inverse_factor*inv_v;
        if (keep_inverse) {
            save(u, inv_u);
            save(v, inv_v);
        }
    }
    sync_saved();
}

// A balanced trace can precede convergence. Accept only a small relative
// correction AND n modes in each direction. The second seven-step pass
// continues the same iterate only for a half-space that failed the first.
fn admittance(chi: vec2f, sign: f32, dest: u32) -> u32 {
    let scale = operator_matrix(chi, rotation);
    var steps = 0u;
    for (var pass_id = 0u; pass_id < 2; pass_id++) {
        for (var step = 1u; step <= 7; step++) {
            steps = pass_id*7+step;
            remember();
            let before = norm(false, 0.0);
            if (steps == 1) {
                first_inverse(chi, scale);
            } else {
                sweep(0u);
            }
            let after = norm(false, 0.0);
            if (lane == 0) {
                decision = atomicLoad(&failed);
                if (!(before > 0 && after > 0)) { decision = 1u; }
            }
            if (workgroupUniformLoad(&decision) != 0) {
                atomicOr(&failed, 1u);
                return steps;
            }
            let gain = sqrt(after/before);
            combine(0.5*gain, 0.5/gain, false);
            if (steps < 5) { continue; }
            let change = norm(true, gain);
            if (lane == 0) {
                var trace = zero;
                for (var i = 0u; i < n; i++) {
                    trace += w[index(i,n+i)];
                }
                let converged = change <= table[4*nn+4]*before*gain;
                let balanced = 2*length(trace) <= table[4*nn+3];
                decision = select(0u, 1u, converged && balanced);
            }
            if (workgroupUniformLoad(&decision) != 0) {
                // W/U = scale (Z22 + sign I) Z12^-1.
                for (var i = lane; i < n; i += workgroup_size_x) {
                    w[index(i,n+i)] += sign*one;
                }
                workgroupBarrier();
                sweep(n);
                for (var p = lane; p < nn; p += workgroup_size_x) {
                    scratch[dest+p] = scale*w[index(p/n,n+p%n)];
                }
                storageBarrier();
                workgroupBarrier();
                return steps;
            }
        }
    }
    atomicOr(&failed, 1u);
    return steps;
}

// Evaluate coth(i k t Z/2) on a thin film, then double the thickness.
// Both polarizations reuse the packed film operator.
fn film_matrix(chi: vec2f, thickness: f32) -> f32 {
    let scale = operator_matrix(chi, one);
    let magnitude = 0.5*thickness*norm(false, 0.0);
    if (lane == 0) {
        decision = u32(ceil(log2(max(1.0, magnitude/0.65))));
    }
    let steps = workgroupUniformLoad(&decision);
    let factor = vec2f(0, ldexp(0.5*thickness, -i32(steps)));
    for (var p = lane; p < packed; p += workgroup_size_x) {
        w[p] = mul(factor, w[p]);
    }
    workgroupBarrier();
    // X^-1 + (3 X^-1 + X/5)^-1, then (C + C^-1)/2.
    remember();
    sweep(0u);
    combine(0.2, 3.0, true);
    sweep(0u);
    combine(1.0, 1.0, false);
    for (var d = 0u; d < steps; d++) {
        remember();
        sweep(0u);
        combine(0.5, 0.5, false);
    }
    return scale;
}

// One augmented right hand side with partial pivoting. Unlike J Z,
// the two surface admittances need not be symmetric.
fn solve(rows: u32, pivot: u32) {
    let stride = rows+1;
    for (var k = 0u; k < rows; k++) {
        if (lane == 0) {
            var best = k;
            var value = read_saved(k*stride+k);
            for (var i = k+1; i < rows; i++) {
                let x = read_saved(i*stride+k);
                if (dot(x,x) > dot(value,value)) {
                    best = i;
                    value = x;
                }
            }
            w[pivot] = vec2f(f32(best),0);
            w[pivot+1] = value;
        }
        sync_saved();
        let row = u32(w[pivot].x);
        // Keep loop bounds uniform around barriers, even for a partial
        // last group of columns (also required by the FXC translator).
        for (var base = 0u; base <= rows; base += workgroup_size_x) {
            let j = base+lane;
            if (j >= k && j <= rows) {
                let old = read_saved(k*stride+j);
                let x = divide(read_saved(row*stride+j), w[pivot+1]);
                if (row != k) { save(row*stride+j, old); }
                save(k*stride+j, x);
            }
        }
        sync_saved();
        for (var base = 0u; base < rows*(rows-k); base += workgroup_size_x) {
            let p = base+lane;
            let i = p/(rows-k);
            let j = k+1+p%(rows-k);
            if (i < rows && i != k) {
                let x = mul(read_saved(i*stride+k), read_saved(k*stride+j));
                save(i*stride+j, read_saved(i*stride+j)-x);
            }
        }
        sync_saved();
    }
}

// Substitute the surface admittances into (C-I) top = (C+I) bottom.
fn film_entry(i: u32, col: u32, rhs: u32, upper: vec2f, lower: vec2f) -> vec2f {
    let row = (i+n)%size;
    let j = col%n;
    let bottom = col >= n && col < size;
    let offset = select(top, sub, bottom);
    let delta = select(-one, one, bottom);
    var value = zero;
    for (var k = 0u; k < n; k++) {
        let c = w[index(row,k+n)] + select(zero, delta, i == k+n);
        let load = select(scratch[offset+k*n+j], w[rhs+k], col == size);
        value += mul(c, load);
    }
    value = mul(select(upper, lower, bottom), value);
    if (col != size) {
        value += w[index(row,j)] + select(zero, delta, i == j);
    }
    return select(value, -value, bottom);
}

fn match_fields(scale: f32, out_base: u32) {
    let rows = select(n, 2*n, coated);
    let rhs = select(0u, packed, coated);
    let field = rhs+n;
    let derivative = field+n;
    let pivot = derivative+n;
    saved = pivot+2;
    let incident = ray*(orders+1)*n;
    for (var i = lane; i < n; i += workgroup_size_x) {
        var value = -one*weights[incident+i].y;
        for (var j = 0u; j < n; j++) {
            value += scratch[top+i*n+j]*weights[incident+j].x;
        }
        w[rhs+i] = value;
    }
    workgroupBarrier();
    for (var pol = 0u; pol < pol_count; pol++) {
        let tm = first_pol+pol != 0;
        let factor = divide(one, select(one, one+media[ray].substrate, tm));
        let upper = divide(select(one, one+media[ray].film, tm), one*scale);
        let lower = mul(upper, factor);
        for (var p = lane; p < rows*(rows+1); p += workgroup_size_x) {
            let i = p/(rows+1);
            let j = p%(rows+1);
            if (coated) {
                save(p, film_entry(i, j, rhs, upper, lower));
            } else if (j == n) {
                save(p, w[rhs+i]);
            } else {
                save(p, scratch[top+i*n+j] - mul(factor, scratch[sub+i*n+j]));
            }
        }
        sync_saved();
        solve(rows, pivot);
        for (var i = lane; i < n; i += workgroup_size_x) {
            w[field+i] = read_saved(i*(rows+1)+rows);
        }
        workgroupBarrier();
        for (var i = lane; i < n; i += workgroup_size_x) {
            var value = zero;
            let offset = select(sub, top, coated);
            for (var j = 0u; j < n; j++) {
                value += mul(scratch[offset+i*n+j], w[field+j]);
            }
            w[derivative+i] = select(mul(factor, value), value-w[rhs+i], coated);
        }
        workgroupBarrier();
        for (var j = lane; j < orders; j += workgroup_size_x) {
            var sum = zero;
            for (var i = 0u; i < n; i++) {
                let weight = weights[incident+(j+1)*n+i];
                sum += weight.x*w[field+i] + weight.y*w[derivative+i];
            }
            output[out_base+pol*orders+j] = sum;
        }
        sync_saved();
    }
}

fn ok() -> bool {
    workgroupBarrier();
    if (lane == 0) { decision = atomicLoad(&failed); }
    return workgroupUniformLoad(&decision) == 0;
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) local: u32) {
    lane = local;
    ray = group.x;
    nn = n*n;
    size = 2*n;
    packed = n*(size+1);
    saved = packed+8*size+16;
    let spill = select(packed, 2*packed, coated);
    top = ray*(2*nn + select(0u, spill, compact));
    sub = top+nn;
    rotation = vec2f(table[4*nn+1], table[4*nn+2]);
    let count = pol_count*orders;
    let base = ray*(count+2);
    if (lane == 0) { atomicStore(&failed, 0u); }
    workgroupBarrier();
    let vacuum_steps = admittance(zero, 1.0, top);
    var substrate_steps = 0u;
    if (ok()) {
        substrate_steps = admittance(media[ray].substrate, -1.0, sub);
    }
    if (ok()) {
        var scale = 1.0;
        if (coated) {
            scale = film_matrix(media[ray].film, media[ray].optical_length);
        }
        match_fields(scale, base);
    }
    if (!ok()) {
        for (var j = lane; j < count; j += workgroup_size_x) {
            output[base+j] = zero;
        }
    }
    if (lane == 0) {
        output[base+count] = vec2f(f32(atomicLoad(&failed)), 0);
        output[base+count+1] = vec2f(f32(vacuum_steps), f32(substrate_steps));
    }
}
