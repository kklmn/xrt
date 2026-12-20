// Shared by zone_plate.wgsl and grating_multilayer.wgsl. Concatenate
// this file with one solver before compiling. One workgroup per ray.
// All matrices are row-major and transposes never conjugate the entries.
override workgroup_size_x: u32 = 64u;
override n: u32;
override center: u32;
override pol_count: u32;
override workspace: u32;
override spill: bool;

struct Wave {
    x: f32,
    delta: f32,       // beta^2 - normal^2
    beta2: f32,
    gap: f32,         // normal - beta for forward propagation
}
var<workgroup> local_data: array<vec2f, workspace>;
var<workgroup> failed: atomic<u32>;
var<workgroup> decision: u32;
var<private> lane: u32;
var<private> ray: u32;
var<private> r: Ray;
var<private> nn: u32;
var<private> offset: u32;
var<private> face: u32;
var<private> dest: u32;

// Six reusable matrix slots. A and B contain the two slab operators
// before the interface match. The last 3n entries hold pivot data.
const a = 0u;
var<private> b: u32;
var<private> h: u32;
var<private> u: u32;
var<private> z: u32;
var<private> t: u32;
var<private> aux: u32;

const zero = vec2f(0);
const one = vec2f(1, 0);

// A one-entry placeholder means the entire workspace is in storage.
// Otherwise keep the slab and pivot data local when only the stack spills.
fn local_size() -> u32 {
    return select(workspace, 0u, workspace == 1u);
}

fn read_at(p: u32) -> vec2f {
    if (spill && p >= local_size()) { return scratch[offset+p-local_size()]; }
    return local_data[p];
}

fn put(p: u32, value: vec2f) {
    if (spill && p >= local_size()) { scratch[offset+p-local_size()] = value; }
    else { local_data[p] = value; }
}

fn sync() {
    if (spill) { storageBarrier(); }
    workgroupBarrier();
}

fn times_i(x: vec2f) -> vec2f {
    return vec2f(-x.y, x.x);
}

fn mul(x: vec2f, y: vec2f) -> vec2f {
    return x.x*y + x.y*times_i(y);
}

fn divide(x: vec2f, y: vec2f) -> vec2f {
    let scale = max(abs(y.x), abs(y.y));
    if (scale < 1e-35) {
        atomicOr(&failed, 1u);
        return zero;
    }
    let d = y/scale;
    return mul(x, vec2f(d.x, -d.y))/(scale*dot(d,d));
}

fn identity(p: u32) -> vec2f {
    return select(zero, one, p/n == p%n);
}

fn beta(i: u32) -> vec2f {
    let value = waves[ray*n+i].beta2;
    return sqrt(abs(value))*select(one, vec2f(0,1), value < 0);
}

fn product(left: u32, right: u32, dst: u32, transpose_left: bool, complement: bool) {
    matrix_product(left, right, dst, transpose_left, false, complement);
}

fn matrix_product(left: u32, right: u32, dst: u32,
                  transpose_left: bool, transpose_right: bool, complement: bool) {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        var sum = zero;
        for (var k = 0u; k < n; k++) {
            let q = select(i*n+k, k*n+i, transpose_left);
            let m = select(k*n+j, j*n+k, transpose_right);
            sum += mul(read_at(left+q), read_at(right+m));
        }
        put(dst+p, select(sum, identity(p)-sum, complement));
    }
    sync();
}

// In-place Gauss-Jordan with partial pivoting. The lane updating row k
// also moves its old entry into the pivot row, avoiding a second copy.
fn invert(mat: u32) {
    let row = aux;
    let col = aux+n;
    let swaps = aux+2*n;
    for (var k = 0u; k < n; k++) {
        if (lane == 0) {
            var best = k;
            var v = read_at(mat+k*n+k);
            for (var i = k+1; i < n; i++) {
                let x = read_at(mat+i*n+k);
                if (dot(x,x) > dot(v,v)) {
                    best = i;
                    v = x;
                }
            }
            put(swaps+k, vec2f(f32(best),0));
        }
        sync();
        let pivot = u32(read_at(swaps+k).x);
        for (var j = lane; j < n; j += workgroup_size_x) {
            put(row+j, read_at(mat+pivot*n+j));
            put(col+j, read_at(mat+select(j,k,j == pivot)*n+k));
        }
        sync();
        let inv = divide(one, read_at(row+k));
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let i = p/n;
            let j = p%n;
            let v = mul(read_at(col+i), inv);
            if (i == k) {
                let x = mul(read_at(row+j), inv);
                if (pivot != k && j != k) {
                    put(mat+pivot*n+j, read_at(mat+p)-mul(read_at(col+pivot), x));
                }
                put(mat+p, select(x, inv, j == k));
            } else if (j == k) {
                put(mat+p, -v);
            } else if (i != pivot) {
                put(mat+p, read_at(mat+p)-mul(v, read_at(row+j)));
            }
        }
        sync();
    }
    for (var i = lane; i < n; i += workgroup_size_x) {
        for (var k = n; k > 0; k--) {
            let pivot = u32(read_at(swaps+k-1).x);
            let p = mat+i*n+k-1;
            let q = mat+i*n+pivot;
            let v = read_at(p);
            put(p, read_at(q));
            put(q, v);
        }
    }
    sync();
}

// The forward expansion needs H - normal^2 I and U - I directly.
// Form the TM differences from the eigenvalues without subtracting ones.
fn operators(tm: bool, forward: bool, land: vec2f, groove: vec2f) {
    let delta = land-groove;
    let even = nn;
    let odd = select(even, even+n+nn, center == 0);
    if (tm) {
        for (var i = lane; i < n; i += workgroup_size_x) {
            let f = table[even+i]*delta;
            let g = groove+table[odd+i]*delta;
            put(aux+i, divide(g, one+g));
            put(aux+n+i, divide(groove+f+mul(land,groove), one+(land-f)));
        }
    }
    sync();
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let j = p%n;
        let wave = waves[ray*n+i];
        var value = identity(p)*select(wave.beta2, wave.delta, forward);
        if (tm) {
            var s = zero;
            var v = zero;
            for (var k = 0u; k < n; k++) {
                let l = n+i*n+k;
                let m = n+j*n+k;
                s += table[odd+l]*table[odd+m]*read_at(aux+k);
                v += table[even+l]*table[even+m]*read_at(aux+n+k);
            }
            value += wave.x*waves[ray*n+j].x*s;
            put(u+p, v+select(identity(p), zero, forward));
        } else {
            value += table[p]*delta + select(zero, groove, i == j);
            put(u+p, select(identity(p), zero, forward));
        }
        put(h+p, value);
    }
    sync();
}

// When the Fourier range approaches cutoff, retain evanescent orders.
// Start with a [9/9] Pade slice and compose its scattering matrices.
fn scattering_slab(tm: bool, thickness: f32, land: vec2f, groove: vec2f) {
    operators(tm, false, land, groove);
    product(u,h,z,false,false);
    for (var i = lane; i < n; i += workgroup_size_x) {
        var sum = 0.0;
        for (var j = 0u; j < n; j++) { sum += length(read_at(z+i*n+j)); }
        put(aux+i, vec2f(sum,0));
    }
    sync();
    if (lane == 0) {
        var norm = 0.0;
        for (var i = 0u; i < n; i++) { norm = max(norm, read_at(aux+i).x); }
        decision = u32(ceil(log2(max(1.0, thickness*sqrt(norm)/5))));
    }
    let steps = workgroupUniformLoad(&decision);
    let x = ldexp(thickness, -i32(steps));
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(z+p, read_at(z+p)*(x*x));
    }
    sync();
    // Even C and normalized odd S of the exponential in Z = x^2 U H.
    product(z,z,t,false,false);
    product(t,z,a,false,false);
    product(t,t,b,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let c = identity(p)-(2.0/17)*read_at(z+p)+(7.0/4080)*read_at(t+p)
                -read_at(a+p)/159120+read_at(b+p)/196035840;
        let s = identity(p)-(7.0/204)*read_at(z+p)+read_at(t+p)/4080
                -read_at(a+p)/2227680+read_at(b+p)/8821612800.0;
        put(a+p, s);
        put(b+p, c);
    }
    sync();
    product(h,a,t,false,false);
    product(a,u,z,false,false);
    // C(HU) = transpose(C(UH)). Neither face requires an inverse of C.
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let q = (p%n)*n+p/n;
        put(h+p, read_at(b+p)-(0.5*x/r.reference)*times_i(read_at(t+p)));
        put(u+p, read_at(b+q)-(0.5*x*r.reference)*times_i(read_at(z+p)));
    }
    sync();
    invert(h);
    invert(u);
    product(b,h,t,false,false);
    product(b,u,z,true,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(a+p, read_at(t+p)-read_at(z+p));
        put(b+p, read_at(t+p)+read_at(z+p)-identity(p));
    }
    sync();
    // Double a reciprocal slab. Restore symmetry after each join.
    for (var j = 0u; j < steps; j++) {
        product(a,a,h,false,true);
        invert(h);
        product(b,h,u,false,false);
        product(u,a,z,false,false);
        product(z,b,h,false,false);
        product(u,b,t,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let q = (p%n)*n+p/n;
            put(a+p, read_at(a+p)+0.5*(read_at(h+p)+read_at(h+q)));
            put(b+p, 0.5*(read_at(t+p)+read_at(t+q)));
        }
        sync();
    }
}
