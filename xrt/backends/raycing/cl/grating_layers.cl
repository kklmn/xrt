// Finite laminar layers. The same land mask and TM eigensystem apply to
// every cross-section. All material arguments are contrasts epsilon - 1.

static void layer_product(int n, __local const reduced_complex *a,
                          __local const reduced_complex *b,
                          __local reduced_complex *result, reduced_real factor)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes) {
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum += prod_c(a[(p/n)*n+k], b[k*n+p%n]);
        result[p] = factor*sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Project the diagonal beta, beta^2 or substrate admittance into a
// physical diagonal and a dense auxiliary block.
static void layer_project(
        int count, int aux, int modes, int squared,
        __global const reduced_real *rays, __global const reduced_real *weights,
        reduced_complex chi, __local reduced_complex *beta,
        __local reduced_complex *projected)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int j = lane; j < modes; j += lanes) {
        reduced_real m = j-modes/2;
        reduced_real b2 = rays[0]*rays[0] + m*(rays[1] + m*rays[2]);
        if (squared)
            beta[j] = r2cmp(b2);
        else if (chi.x == 0 && chi.y == 0)
            beta[j] = (b2 < 0 ? cmpi1 : cmp1)*sqrt(fabs(b2));
        else {
            reduced_complex b = sqrt_c(chi + r2cmp(b2));
            beta[j] = b.y < 0 ? -b : b;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < count+aux*aux; p += lanes) {
        if (p < count)
            projected[p] = beta[modes/2-p];
        else {
            reduced_complex sum = cmp0;
            for (int j = 0; j < modes; ++j)
                sum += weights[j*aux*aux+p-count]*beta[j];
            projected[p] = sum;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline reduced_complex layer_entry(
        int i, int j, int count, int aux, __local const reduced_complex *projected)
{
    if (i >= count && j >= count)
        return projected[(i-count)*aux+j];
    return i == j ? projected[i] : cmp0;
}

// The layer starts at a thickness x/k small enough for the series in
// grating_layers._propagate. A and the load Y may live in device scratch
// on devices with limited local memory. The products and sweeps stay local.
static int layer_propagate(
        int n, int count, int modes, int tm, int compact, reduced_real length,
        reduced_complex land, reduced_complex groove,
        __global const reduced_real *rays, __global const reduced_real *mask,
        __global const reduced_real *spectrum, __local const reduced_complex *d,
        __local reduced_complex *e, __local reduced_complex *first,
        __local reduced_complex *second, __local reduced_complex *adj,
        __local reduced_complex *column, __local reduced_complex *a,
        __local reduced_complex *y, __global reduced_complex *saved)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int nn = n*n, stride = 2*n+1;
    reduced_complex delta = land-groove;
    reduced_complex diagonal = tm ? rec_c(cmp1+groove) : cmp1;
    reduced_complex offset = tm ? rec_c(cmp1+land)-diagonal : cmp0;
    if (tm) {
        for (int k = lane; k < modes; k += lanes) {
            reduced_complex chi = groove + delta*spectrum[k*stride];
            column[k] = div_c(chi, cmp1+chi);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // E starts as H. The first buffer holds M for TM.
    for (int p = lane; p < nn; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex h = layer_entry(i, j, count, n-count, d);
        if (tm) {
            for (int k = 0; k < modes; ++k) {
                __global const reduced_real *u = spectrum + k*stride + 1;
                reduced_real gi = rays[3]*u[i] + rays[4]*u[n+i];
                reduced_real gj = rays[3]*u[j] + rays[4]*u[n+j];
                h += column[k]*(gi*gj);
            }
            first[p] = (i == j ? diagonal : cmp0) + offset*mask[p];
        } else
            h += (i == j ? groove : cmp0) + delta*mask[p];
        e[p] = h;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Q^2 = M^-1 H. TE has M = I.
    __local reduced_complex *q2 = e;
    if (tm) {
        reduced_negative_inverse(first, n, first, first, adj, column);
        layer_product(n, first, e, second, -ONE);
        q2 = second;
    }
    for (int i = lane; i < n; i += lanes) {
        reduced_real sum = 0;
        for (int j = 0; j < n; ++j)
            sum += abs_c(q2[i*n+j]);
        column[i] = r2cmp(sum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    reduced_real norm = 0;
    for (int i = 0; i < n; ++i)
        norm = fmax(norm, column[i].x);
    reduced_real limit = sizeof(reduced_real) == 4 ? (reduced_real)0.25 : (reduced_real)0.025;
    int steps = (int)ceil(log2(fmax(ONE, length*sqrt(norm)/limit)));
    reduced_real x = ldexp(length, -steps), xx = x*x;
    layer_product(n, e, q2, first, ONE);
    for (int p = lane; p < nn; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex m = (i == j ? diagonal : cmp0) + offset*mask[p];
        reduced_complex h3 = cmp0;
        for (int k = 0; k < n; ++k)
            h3 += prod_c(first[i*n+k], q2[k*n+j]);
        reduced_complex value = prod_c(cmpi1/x,
            m - xx*(e[p]/3 + xx*(first[p]/45 + (xx*2/945)*h3)));
        if (compact)
            saved[p] = value;
        else
            a[p] = value;
        // TE reads Q^2 from E, TM reads it from the second buffer.
        // Write the new E to the other buffer.
        reduced_complex next = prod_c(-HALF*x*cmpi1,
            e[p] + xx*(first[p]/12 + (xx/120)*h3));
        if (tm)
            e[p] = next;
        else
            second[p] = next;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (!tm) {
        for (int p = lane; p < nn; p += lanes)
            e[p] = second[p];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Double E' = 2E - E A^-1 E and A' = (A + E')/2. The last pass
    // instead matches the load Y with E -> E+Y, A -> A+Y.
    int repeats = 1;
    for (int step = 0; step < steps+repeats; ++step) {
        int match = step >= steps;
        for (int p = lane; p < nn; p += lanes) {
            first[p] = compact ? saved[p] : a[p];
            if (match) {
                reduced_complex load = compact ? saved[nn+p] : y[p];
                first[p] += load;
                e[p] += load;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __local reduced_complex *inv = reduced_negative_inverse(
            first, n, second, first, adj, column);
        __local reduced_complex *tmp = inv == first ? second : first;
        // A^-1 E grows near a pole of cot(x Q). In single precision
        // finish with repeated matches of the current layer if doubling
        // would lose significant digits. Check every doubling, including
        // early poles in optically thick gratings.
        int check = sizeof(reduced_real) == 4 && !match;
        __local int *pole = (__local int *)adj;
        if (check && lane == 0)
            *pole = 0;
        layer_product(n, inv, e, tmp, ONE);
        if (check) {
            for (int p = lane; p < nn; p += lanes)
                if (!(abs_c2(tmp[p]) <= 24*24))
                    atomic_or(pole, 1);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (*pole) {
                // Bound the work at 64 matches. For earlier poles the host
                // retries this ray in double precision.
                if (steps-step > 6)
                    return 0;
                repeats = 1 << (steps-step);
                step = steps-1;
                barrier(CLK_LOCAL_MEM_FENCE);
                continue;
            }
        }
        layer_product(n, e, tmp, inv, ONE);
        for (int p = lane; p < nn; p += lanes) {
            reduced_complex value = 2*e[p] + HALF*(inv[p] + inv[(p%n)*n+p/n]);
            if (match) {
                reduced_complex load = compact ? saved[nn+p] : y[p];
                e[p] -= load;
                if (compact)
                    saved[nn+p] = value - load;
                else
                    y[p] = value - load;
            } else {
                e[p] = value;
                if (compact)
                    saved[p] = HALF*(saved[p]+value);
                else
                    a[p] = HALF*(a[p]+value);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
    return 1;
}

__kernel void get_amplitude_grating_layers(
        int n, int count, int modes, int orders, int firstPol, int pols, int compact,
        reduced_real depth, reduced_real thickness, reduced_real gain,
        __global const reduced_real *rays, __global const reduced_complex *materials,
        __global const int *selected, __global const reduced_real *mask,
        __global const reduced_real *weights, __global const reduced_real *spectrum,
        __global reduced_complex *output, __global reduced_complex *saved,
        __local reduced_complex *work)
{
    int ray = get_group_id(0), lane = get_local_id(0), lanes = get_local_size(0);
    int nn = n*n, aux = n-count;
    rays += 6*ray;
    selected += orders*ray;
    output += orders*pols*ray;
    reduced_complex substrate = materials[thickness > 0 ? 2*ray : ray];
    reduced_complex film = thickness > 0 ? materials[2*ray+1] : cmp0;
    if (compact)
        saved += (size_t)ray*2*nn;
    __local reduced_complex *e = work;
    __local reduced_complex *first = e + nn;
    __local reduced_complex *second = first + nn;
    __local reduced_complex *a = compact ? first : second + nn;
    __local reduced_complex *y = compact ? second : a + nn;
    __local reduced_complex *projected = y + nn;
    __local reduced_complex *adj = projected + count + aux*aux;
    __local reduced_complex *column = adj + 16;

    for (int pol = 0; pol < pols; ++pol) {
        int tm = firstPol+pol;
        if (isinf(depth)) {
            // Only the upper coating/vacuum layer remains above the
            // semi-infinite grating. Start with its outgoing admittance.
            layer_project(count, aux, modes, 1, rays, weights, cmp0, column, projected);
            for (int p = lane; p < nn; p += lanes)
                e[p] = layer_entry(p/n, p%n, count, aux, projected) + substrate*mask[p];
            barrier(CLK_LOCAL_MEM_FENCE);
            reduced_root(n, gain, e, y, first, first, adj, column);
            if (tm)
                reduced_tm_updates(n, modes, substrate, rays[3], rays[4], mask, spectrum,
                                   e, y, first, first, adj, column);
        } else {
            layer_project(count, aux, modes, 0, rays, weights, substrate, column, projected);
            for (int p = lane; p < nn; p += lanes) {
                reduced_complex b = layer_entry(p/n, p%n, count, aux, projected);
                y[p] = tm ? div_c(b, cmp1+substrate) : b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            layer_project(count, aux, modes, 1, rays, weights, cmp0, column, projected);
        }
        if (compact) {
            for (int p = lane; p < nn; p += lanes)
                saved[nn+p] = y[p];
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        }

        // From the substrate to vacuum, as in grating_layers._layers.
        for (int layer = isinf(depth) ? 2 : 0; layer < 3; ++layer) {
            reduced_real width = fmin(depth, thickness);
            reduced_complex land = substrate, groove = film;
            if (layer == 1) {
                width = fabs(depth-thickness);
                if (depth > thickness)
                    groove = cmp0;
                else
                    land = film;
            } else if (layer == 2) {
                land = film;
                groove = cmp0;
            }
            if (width > 0 && !layer_propagate(
                    n, count, modes, tm, compact, width*rays[5], land, groove,
                    rays, mask, spectrum, projected, e, first, second,
                    adj, column, a, y, saved)) {
                for (int j = lane; j < orders*pols; j += lanes)
                    output[j] = (reduced_complex)(NAN, NAN);
                return;
            }
        }
        if (compact) {
            for (int p = lane; p < nn; p += lanes)
                e[p] = saved[nn+p];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        layer_project(count, aux, modes, 0, rays, weights, cmp0, column, projected);
        reduced_match(n, count, orders, rays[0], compact ? e : y, projected,
                      first, second, adj, column, selected, output+pol*orders);
    }
}
