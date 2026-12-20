// Binary zone plate in a paired, signed or full Fourier basis.
// Compile after grating_slab.wgsl.
struct Ray {
    chi: vec2f,
    phase: vec2f,
    normal: f32,
    thickness: f32,   // k times the patterned height
    reference: f32,
    scaled_phase: f32,
    degree: f32,
    steps: f32,
    first_pol: f32,
    reflect: f32,
}
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
@group(0) @binding(1) var<storage, read> waves: array<Wave>;
// Support admittance, exit factor and reflection, per ray and polarization.
@group(0) @binding(2) var<storage, read> boundary: array<vec2f>;
// Land mask followed by the even and (for cosine modes) odd eigensystems.
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> scratch: array<vec2f>;

// Small propagation increment around the vacuum carrier. Return
// A = (2D)^-1 (Y-D) with D = diag(beta), and B = P, the propagator.
fn forward_slab(tm: bool, degree: u32, steps: u32) {
    operators(tm, true, r.chi, zero);
    product(u,h,z,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let residual = read_at(u+p)+(read_at(h+p)+read_at(z+p))/(r.normal*r.normal);
        put(z+p, residual);
        put(a+p, 0.5*residual);
        put(b+p, 0.5*residual);
    }
    sync();
    // R = sqrt(I + residual) - I.
    for (var j = 2u; j <= degree; j++) {
        product(b,z,t,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let term = ((1.5-f32(j))/f32(j))*read_at(t+p);
            put(b+p, term);
            put(a+p, read_at(a+p)+term);
        }
        sync();
    }
    // For TM, Y-normal I = normal*(R + dM + dM R).
    if (tm) {
        let factor = divide(-r.chi, one+r.chi);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            put(u+p, table[p]*factor);
        }
    }
    sync();
    product(u,a,h,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        let root = read_at(a+p);
        let dy = r.normal*(root+read_at(u+p)+read_at(h+p));
        put(a+p, (dy+identity(p)*waves[ray*n+i].gap)/(2*beta(i).x));
        put(z+p, r.scaled_phase*times_i(root));
    }
    sync();
    // Degree-six exp(X)-I using three products, followed by doubling.
    product(z,z,h,false,false);
    product(h,z,u,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(t+p, identity(p)/6 + read_at(z+p)/24 + read_at(h+p)/120 + read_at(u+p)/720);
    }
    sync();
    product(u,t,b,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(b+p, read_at(b+p)+read_at(z+p)+0.5*read_at(h+p));
    }
    sync();
    for (var j = 0u; j < steps; j++) {
        product(b,b,t,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            put(b+p, 2*read_at(b+p)+read_at(t+p));
        }
        sync();
    }
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(b+p, mul(r.phase, identity(p)+read_at(b+p)));
    }
    sync();
}

fn row_dot(mat: u32, i: u32, vec: u32) -> vec2f {
    var value = zero;
    for (var j = 0u; j < n; j++) {
        value += mul(read_at(mat+i*n+j), read_at(vec+j));
    }
    return value;
}

fn emit(i: u32, reflected: vec2f, transmitted: vec2f) {
    output[dest+i] = select(mul(transmitted, boundary[face+n+i]),
                            reflected, r.reflect != 0);
    // Test the patterned layer alone. The load gives flux entering the
    // support even if the membrane absorbs or has no rear interface.
    // Paired modes still have unit norm here, before splitting +/- orders.
    let power = beta(i).x*dot(reflected,reflected)
              + boundary[face+i].x*dot(transmitted,transmitted);
    put(aux+i, vec2f(power,0));
}

fn check_power() {
    if (lane == 0) {
        var total = 0.0;
        for (var i = 0u; i < n; i++) { total += read_at(aux+i).x; }
        let defect = total/r.normal - 1;
        // A narrow resonance can amplify roundoff even with good pivots.
        // Only a lossless pattern must return all of the incident power.
        if (defect > 5e-5 || (r.chi.y == 0 && defect < -5e-5)) {
            atomicOr(&failed, 2u);
        }
    }
    sync();
}

// Four round trips of the incident column. With d down at the entrance,
// g up at the exit and R the diagonal support reflection, solve
// g = R P d + (I+R) A (P d - g),  d - e = A (P g - d).
fn iterate_faces() -> bool {
    let down = h;
    let up = down+n;
    let bottom = up+n;
    let back = bottom+n;
    let diff = back+n;
    let delta = diff+n;
    let errors = delta+n;
    for (var i = lane; i < n; i += workgroup_size_x) {
        put(down+i, select(zero, one, i == center));
        put(up+i, zero);
    }
    sync();
    for (var j = 0u; j < 4; j++) {
        for (var i = lane; i < n; i += workgroup_size_x) {
            let value = row_dot(b,i,down);
            put(bottom+i, value);
            put(diff+i, value-read_at(up+i));
        }
        sync();
        for (var i = lane; i < n; i += workgroup_size_x) {
            let rho = boundary[face+2*n+i];
            put(up+i, mul(rho,read_at(bottom+i))+mul(one+rho,row_dot(a,i,diff)));
        }
        sync();
        for (var i = lane; i < n; i += workgroup_size_x) {
            let value = row_dot(b,i,up);
            put(back+i, value);
            put(diff+i, value-read_at(down+i));
        }
        sync();
        for (var i = lane; i < n; i += workgroup_size_x) {
            let value = row_dot(a,i,diff);
            put(delta+i, value);
            put(down+i, value+select(zero, one, i == center));
        }
        sync();
    }
    // Test both interface equations on the final pair before accepting it.
    for (var i = lane; i < n; i += workgroup_size_x) {
        let value = row_dot(b,i,down);
        put(bottom+i, value);
        put(diff+i, value-read_at(up+i));
    }
    sync();
    for (var i = lane; i < n; i += workgroup_size_x) {
        let rho = boundary[face+2*n+i];
        let x = read_at(up+i)-mul(rho,read_at(bottom+i))-mul(one+rho,row_dot(a,i,diff));
        put(errors+i, vec2f(dot(x,x),0));
    }
    sync();
    for (var i = lane; i < n; i += workgroup_size_x) {
        put(diff+i, read_at(back+i)-read_at(down+i));
    }
    sync();
    for (var i = lane; i < n; i += workgroup_size_x) {
        let x = read_at(delta+i)-row_dot(a,i,diff);
        put(errors+i, read_at(errors+i)+vec2f(dot(x,x),0));
    }
    sync();
    if (lane == 0) {
        var error2 = 0.0;
        for (var i = 0u; i < n; i++) { error2 += read_at(errors+i).x; }
        decision = select(0u, 1u, error2 <= 1e-14);
    }
    let converged = workgroupUniformLoad(&decision) != 0;
    if (converged) {
        for (var i = lane; i < n; i += workgroup_size_x) {
            emit(i, read_at(delta+i)+read_at(back+i), read_at(bottom+i)+read_at(up+i));
        }
    }
    sync();
    return converged;
}

// Eliminate the wave returning from the support. In the forward case
// solve the same equations as iterate_faces, retaining A and d - e
// to preserve weak reflection. Otherwise A and B are slab scattering
// matrices at the reference admittance.
fn direct_faces(forward: bool) {
    let y = one*r.reference;
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let i = p/n;
        if (forward) {
            let rho = boundary[face+2*n+i];
            let coupling = mul(one+rho, read_at(a+p));
            put(h+p, identity(p)+coupling);
            put(z+p, mul(rho,identity(p))+coupling);
        } else {
            let load = boundary[face+i];
            put(h+p, mul(load-y,read_at(a+p))+mul(load+y,identity(p)));
            put(z+p, mul(y-load,read_at(b+p)));
        }
    }
    sync();
    invert(h);
    if (forward) {
        product(z,b,u,false,false);
        product(h,u,t,false,false);
    } else {
        product(h,z,t,false,false);
    }
    product(b,t,u,false,false);
    if (forward) {
        // z = A (back - I), h = (I - z)^-1.
        product(a,u,z,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let delta = read_at(z+p)-read_at(a+p);
            put(h+p, identity(p)-delta);
            put(u+p, read_at(u+p)+delta);
            put(t+p, read_at(t+p)+read_at(b+p));
        }
    } else {
        product(a,t,z,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let d = beta(p/n);
            let back = read_at(a+p)+read_at(u+p);
            put(h+p, mul(d-y,back)+mul(d+y,identity(p)));
            // Use the entrance equation to remove the incident wave
            // analytically instead of subtracting two nearly equal fields.
            put(u+p, divide(2*r.reference*back, d+y));
            put(t+p, read_at(b+p)+read_at(t+p)+read_at(z+p));
        }
    }
    sync();
    invert(h);
    for (var i = lane; i < n; i += workgroup_size_x) {
        var reflected = zero;
        var transmitted = zero;
        for (var j = 0u; j < n; j++) {
            let down = read_at(h+j*n+center);
            reflected += mul(read_at(u+i*n+j), down);
            transmitted += mul(read_at(t+i*n+j), down);
        }
        if (!forward) {
            reflected *= 2*r.normal;
            transmitted *= 2*r.normal;
            if (i == center) {
                reflected += one*((r.normal-r.reference)/(r.normal+r.reference));
            }
        }
        emit(i, reflected, transmitted);
    }
    sync();
}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) local: u32) {
    ray = group.x;
    lane = local;
    r = rays[ray];
    nn = n*n;
    b = nn;
    h = 2*nn;
    u = 3*nn;
    z = 4*nn;
    t = 5*nn;
    aux = 6*nn;
    offset = ray*max(6*nn+3*n, 3*nn+7*n);
    let base = ray*(pol_count*n+1);
    if (lane == 0) {
        atomicStore(&failed, 0u);
        decision = u32(r.degree);
    }
    let degree = workgroupUniformLoad(&decision);
    if (lane == 0) { decision = u32(r.steps); }
    let steps = workgroupUniformLoad(&decision);
    for (var pol = 0u; pol < pol_count; pol++) {
        face = (ray*pol_count+pol)*3*n;
        dest = base+pol*n;
        let tm = u32(r.first_pol)+pol != 0;
        if (degree != 0) {
            forward_slab(tm, degree, steps);
            if (!iterate_faces()) { direct_faces(true); }
        } else {
            scattering_slab(tm, r.thickness, r.chi, zero);
            direct_faces(false);
        }
        check_power();
    }
    workgroupBarrier();
    if (lane == 0) {
        output[base+pol_count*n] = vec2f(f32(atomicLoad(&failed)),0);
    }
}
