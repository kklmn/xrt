// Multilayer grating. Compile after grating_slab.wgsl.
// One workgroup composes the ridge and groove stacks for a single ray.
override first_pol: u32;
override transmit: bool;
override track_exit: bool;

struct Ray {
    normal: f32,
    k: f32,
    reference: f32,
    lossless: f32,
}
struct Layer {
    width: f32,
    land: u32,
    groove: u32,
    repeats: u32,  // zero continues this cell, positive closes it
}
@group(0) @binding(0) var<storage, read> rays: array<Ray>;
@group(0) @binding(1) var<storage, read> waves: array<Wave>;
@group(0) @binding(2) var<storage, read> boundary: array<vec2f>;
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read> media: array<vec2f>;
@group(0) @binding(5) var<storage, read> plan: array<Layer>;
@group(0) @binding(6) var<storage, read_write> output: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> scratch: array<vec2f>;

// Cell reflections from above and below, with upward transmission
// between them. Reciprocity gives downward transmission by transposing.
var<private> upper: u32;
var<private> across: u32;
var<private> lower: u32;
var<private> response: u32;
var<private> through: u32;

fn symmetric(mat: u32, p: u32) -> vec2f {
    return 0.5*(read_at(mat+p) + read_at(mat+(p%n)*n+p/n));
}

fn start_cell() {
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(upper+p, read_at(a+p));
        put(across+p, read_at(b+p));
        put(lower+p, read_at(a+p));
    }
    sync();
}

// Redheffer product of (top, up, bottom) above the current cell.
// Read all blocks before replacing them so a cell may join itself.
fn join_cell(top: u32, up: u32, bottom: u32) {
    product(upper,bottom,h,false,true);
    invert(h);
    product(up,h,u,false,false);
    product(u,upper,z,false,false);
    matrix_product(z,up,t,false,true,false);
    product(h,across,u,false,false);
    product(bottom,u,z,false,false);
    product(across,z,h,true,false);
    product(up,u,z,false,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(upper+p, read_at(top+p)+symmetric(t,p));
        put(across+p, read_at(z+p));
        put(lower+p, read_at(lower+p)+symmetric(h,p));
    }
    sync();
}

// Add a complete cell above the loaded stack. Keep the transmission
// transposed to reuse U = across (I - response lower)^-1 for both beams.
fn load_cell() {
    product(response,lower,h,false,true);
    invert(h);
    product(across,h,u,false,false);
    if (track_exit) {
        product(u,through,z,false,false);
        for (var p = lane; p < nn; p += workgroup_size_x) {
            put(through+p, read_at(z+p));
        }
        sync();
    }
    product(u,response,z,false,false);
    matrix_product(z,across,u,false,true,false);
    for (var p = lane; p < nn; p += workgroup_size_x) {
        put(response+p, read_at(upper+p)+symmetric(u,p));
    }
    sync();
}

fn illuminate() {
    // Match to vacuum. Only the central column of the inverse is incident.
    let y = one*r.reference;
    for (var p = lane; p < nn; p += workgroup_size_x) {
        let d = beta(p/n);
        put(h+p, mul(d-y,read_at(response+p))+mul(d+y,identity(p)));
    }
    sync();
    invert(h);
    for (var i = lane; i < n; i += workgroup_size_x) {
        var reflected = zero;
        var transmitted = zero;
        for (var j = 0u; j < n; j++) {
            let down = (2*r.normal)*read_at(h+j*n+center);
            reflected += mul(read_at(response+i*n+j), down);
            if (track_exit) {
                transmitted += mul(read_at(through+j*n+i), down);
            }
        }
        // Subtract the incident field analytically to avoid cancellation
        // when the stack reflects only a small fraction of the wave.
        let d = beta(i);
        reflected = divide((2*r.reference)*reflected, d+y);
        if (i == center) {
            reflected += one*((r.normal-r.reference)/(r.normal+r.reference));
        }
        output[dest+i] = select(reflected, transmitted, transmit);
        // In reflection mode the substrate load already weights the exit
        // field by the square root of its real admittance.
        let power = d.x*dot(reflected,reflected)
                  + select(1.0, d.x, transmit)*dot(transmitted,transmitted);
        put(aux+i, vec2f(power,0));
    }
    sync();
    if (lane == 0) {
        var total = 0.0;
        for (var i = 0u; i < n; i++) { total += read_at(aux+i).x; }
        let defect = total/r.normal-1;
        if (defect > 5e-5 || (r.lossless != 0 && defect < -5e-5)) {
            atomicOr(&failed, 2u);
        }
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
    upper = aux+3*n;
    across = upper+nn;
    lower = across+nn;
    response = lower+nn;
    through = response+nn;
    let total = through+select(0u, nn, track_exit);
    offset = ray*(total-local_size());
    let base = ray*(pol_count*n+1);
    let start = ray*(arrayLength(&media)/arrayLength(&rays));
    if (lane == 0) {
        atomicStore(&failed, 0u);
        decision = arrayLength(&plan);
    }
    let count = workgroupUniformLoad(&decision);
    for (var pol = 0u; pol < pol_count; pol++) {
        face = (ray*pol_count+pol)*n*select(1u, 2u, track_exit);
        dest = base+pol*n;
        for (var p = lane; p < nn; p += workgroup_size_x) {
            let i = p/n;
            put(response+p, select(zero, boundary[face+i], i == p%n));
            if (track_exit) {
                put(through+p, select(zero, boundary[face+n+i], i == p%n));
            }
        }
        sync();
        var new_cell = true;
        for (var j = 0u; j < count; j++) {
            let layer = plan[j];
            scattering_slab(first_pol+pol != 0, layer.width*r.k,
                            media[start+layer.land], media[start+layer.groove]);
            if (new_cell) { start_cell(); }
            else { join_cell(a,b,a); }

            // All lanes must take the same sequence of barrier-containing
            // products. Consume the integer repeat count one bit at a time.
            if (lane == 0) { decision = layer.repeats; }
            var remaining = workgroupUniformLoad(&decision);
            new_cell = remaining != 0;
            while (remaining != 0) {
                if ((remaining & 1u) != 0) { load_cell(); }
                remaining >>= 1u;
                if (remaining != 0) { join_cell(upper,across,lower); }
            }
        }
        illuminate();
    }
    if (lane == 0) {
        output[base+pol_count*n] = vec2f(f32(atomicLoad(&failed)),0);
    }
}
