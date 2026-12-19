// Sum sqrt(I + x) - I or exp(x) - I without forming the identity term.
static void MG(series)(int n, int root, int degree, MG_MEM const reduced_complex *x,
                       MG_MEM reduced_complex *sum, MG_MEM reduced_complex *term,
                       MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes)
        sum[p] = term[p] = root ? HALF*x[p] : x[p];
    barrier(MG_FENCE);
    for (int j = 2; j <= degree; ++j) {
        MG(product)(n, term, x, work, 0, 0, 0);
        reduced_real factor = (root ? ONE+HALF-j : ONE)/j;
        for (int p = lane; p < n*n; p += lanes) {
            term[p] = factor*work[p];
            sum[p] += term[p];
        }
        barrier(MG_FENCE);
    }
}

// FP32 exp(X)-I in three products for the scaled argument from _carrier:
// X + X^2/2 + X^3 (I/6 + X/24 + X^2/120 + X^3/720).
static void MG(exp_increment)(int n, MG_MEM const reduced_complex *x,
                              MG_MEM reduced_complex *out, MG_MEM reduced_complex *square,
                              MG_MEM reduced_complex *cube, MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    MG(product)(n, x, x, square, 0, 0, 0);
    MG(product)(n, square, x, cube, 0, 0, 0);
    for (int p = lane; p < n*n; p += lanes)
        work[p] = (p/n == p%n ? cmp1/6 : cmp0) + x[p]/24 + square[p]/120 + cube[p]/720;
    barrier(MG_FENCE);
    MG(product)(n, cube, work, out, 0, 0, 0);
    for (int p = lane; p < n*n; p += lanes)
        out[p] += x[p] + HALF*square[p];
    barrier(MG_FENCE);
}

// Near normal incidence compute Q/normal - I, then restore the host carrier.
// Return propagation P in b and either Y - normal I (FP32) or Y (FP64) in a.
static void MG(forward)(
        int n, int tm, reduced_real height, __global const reduced_real *ray,
        reduced_complex chi, __global const reduced_real *mask,
        __global const reduced_real *spectrum, __global const reduced_real *modes,
        MG_MEM reduced_complex *a)
{
    int nn = n*n, lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *b = a+nn, *residual = b+nn, *root = residual+nn;
    MG_MEM reduced_complex *temp = root+nn, *prop = temp+nn, *aux = prop+nn;
    reduced_real normal = ray[0];
    MG(operators)(n, tm, 1, chi, cmp0, ray, mask, spectrum, modes, a, b, aux);
    if (tm)
        MG(product)(n, b, a, residual, 0, 0, 0);
    for (int p = lane; p < nn; p += lanes)
        residual[p] = tm ? b[p] + (a[p]+residual[p])/(normal*normal)
                         : a[p]/(normal*normal);
    barrier(MG_FENCE);
    MG(series)(n, 1, (int)ray[7], residual, root, temp, prop);
    int steps = (int)ray[8];
    reduced_real length = ldexp(height*ray[3]*normal, -steps);
    // In FP32 form Y - normal I directly. For TM, with M = I + dM
    // and R = Q/normal - I, this is normal*(R + dM + dM R).
    int fp32 = sizeof(reduced_real) == 4;
    for (int p = lane; p < nn; p += lanes) {
        reduced_complex id = !fp32 && p/n == p%n ? cmp1 : cmp0;
        residual[p] = prod_c(cmpi1*length, root[p]);
        temp[p] = normal*(id+root[p]);
        if (tm)
            b[p] = id-mask[p]*div_c(chi, cmp1+chi);
        else
            a[p] = temp[p];
    }
    barrier(MG_FENCE);
    if (tm) {
        MG(product)(n, b, temp, a, 0, 0, 0);
        if (fp32) {
            for (int p = lane; p < nn; p += lanes)
                a[p] += temp[p] + normal*b[p];
            barrier(MG_FENCE);
        }
    }

    if (fp32)
        MG(exp_increment)(n, residual, b, root, temp, prop);
    else
        MG(series)(n, 0, 10, residual, b, temp, prop);
    for (int j = 0; j < steps; ++j) {
        MG(product)(n, b, b, temp, 0, 0, 0);
        for (int p = lane; p < nn; p += lanes)
            b[p] = 2*b[p]+temp[p];
        barrier(MG_FENCE);
    }
    reduced_complex phase = (reduced_complex)(ray[5], ray[6]);
    for (int p = lane; p < nn; p += lanes) {
        b[p] = prod_c(phase, p/n == p%n ? cmp1+b[p] : b[p]);
    }
    barrier(MG_FENCE);
}

static inline reduced_complex MG(row_dot)(int n, int i, MG_MEM const reduced_complex *matrix,
                                          MG_MEM const reduced_complex *vector)
{
    reduced_complex sum = cmp0;
    for (int k = 0; k < n; ++k)
        sum += prod_c(matrix[i*n+k], vector[k]);
    return sum;
}

// Only e_center is incident. Iterate the two interface equations on vectors
// d (down at the entrance) and g (up at the exit), including internal returns.
// For vacuum admittance D = diag(beta), load B and forward propagator P:
//   A = (2D)^-1 (Y-D),  r = (D-B)/(D+B)
//   g = r P d + (I+r) A (P d - g)
//   d = e_center + A (P g - d).
// All beta are real and positive within the forward bound.
static int MG(match_forward)(
        int n, int center, int orders, int reflect, __global const reduced_real *ray,
        __global const reduced_real *modes, __global const int *selected,
        __global const reduced_complex *support, __global reduced_complex *output,
        MG_MEM const reduced_complex *dy, MG_MEM const reduced_complex *prop,
        MG_MEM reduced_complex *a, MG_MEM const reduced_complex *beta,
        MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *down = work, *up = down+n, *r = up+n;
    MG_MEM reduced_complex *bottom = r+n, *back = bottom+n;
    MG_MEM reduced_complex *delta = back+n, *diff = delta+n;
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n;
        // Recover normal - beta without subtracting nearly equal roots.
        reduced_real shift = modes[i]*ray[2];
        reduced_real gap = shift*(2*ray[1]+shift)/(ray[0]+beta[i].x);
        a[p] = (dy[p] + (i == p%n ? r2cmp(gap) : cmp0))/(2*beta[i].x);
    }
    for (int i = lane; i < n; i += lanes) {
        r[i] = support ? div_c(beta[i]-support[i], beta[i]+support[i]) : cmp0;
        down[i] = i == center ? cmp1 : cmp0;
        up[i] = cmp0;
    }
    barrier(MG_FENCE);
    for (int step = 0; step < 4; ++step) {
        for (int i = lane; i < n; i += lanes) {
            bottom[i] = MG(row_dot)(n, i, prop, down);
            diff[i] = bottom[i]-up[i];
        }
        barrier(MG_FENCE);
        for (int i = lane; i < n; i += lanes)
            up[i] = prod_c(r[i], bottom[i]) + prod_c(cmp1+r[i], MG(row_dot)(n, i, a, diff));
        barrier(MG_FENCE);
        for (int i = lane; i < n; i += lanes) {
            back[i] = MG(row_dot)(n, i, prop, up);
            diff[i] = back[i]-down[i];
        }
        barrier(MG_FENCE);
        for (int i = lane; i < n; i += lanes) {
            delta[i] = MG(row_dot)(n, i, a, diff);
            down[i] = delta[i] + (i == center ? cmp1 : cmp0);
        }
        barrier(MG_FENCE);
    }

    // Check both equations on the final pair. Reuse r for squared residuals.
    for (int i = lane; i < n; i += lanes) {
        bottom[i] = MG(row_dot)(n, i, prop, down);
        diff[i] = bottom[i]-up[i];
    }
    barrier(MG_FENCE);
    for (int i = lane; i < n; i += lanes) {
        reduced_complex lower = up[i] - prod_c(r[i], bottom[i])
            - prod_c(cmp1+r[i], MG(row_dot)(n, i, a, diff));
        r[i] = r2cmp(abs_c2(lower));
    }
    barrier(MG_FENCE);
    for (int i = lane; i < n; i += lanes)
        diff[i] = back[i]-down[i];
    barrier(MG_FENCE);
    for (int i = lane; i < n; i += lanes)
        r[i].x += abs_c2(delta[i]-MG(row_dot)(n, i, a, diff));
    barrier(MG_FENCE);
    if (lane == 0) {
        reduced_real error2 = 0;
        for (int i = 0; i < n; ++i)
            error2 += r[i].x;
        diff[0] = r2cmp(error2);
    }
    barrier(MG_FENCE);
    // Share one decision across the group before reusing the workspace.
    int converged = diff[0].x <= 1.e-14f;
    barrier(MG_FENCE);
    if (!converged)
        return 0;

    for (int j = lane; j < orders; j += lanes) {
        int i = selected[j];
        reduced_complex field = reflect ? delta[i]+back[i] : bottom[i]+up[i];
        if (support && !reflect)
            field = prod_c(field, support[n+i]);
        output[j] = field;
    }
    barrier(MG_FENCE);
    return 1;
}

// Match the patterned slab to a uniform membrane (or directly to vacuum).
// The direct solve uses Y,P in the forward basis and the reflected and
// transmitted fields at reference admittance ref in the scattering basis.
static void MG(binary)(
        int n, reduced_real height, int orders, int firstPol, int pols, int reflect,
        reduced_real limit, __global const reduced_real *ray, reduced_complex chi,
        __global const int *selected, __global const reduced_complex *support,
        __global const reduced_real *mask, __global const reduced_real *spectrum,
        __global const reduced_real *modes, int center,
        __global reduced_complex *output, MG_MEM reduced_complex *a)
{
    int nn = n*n, lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *b = a+nn, *u = b+nn, *v = u+nn;
    MG_MEM reduced_complex *w = v+nn, *up = w+nn, *aux = up+nn;
    int forward = ray[7] > 0;
    reduced_complex ref = r2cmp(ray[4]);
    for (int pol = 0; pol < pols; ++pol) {
        if (forward)
            MG(forward)(n, firstPol+pol, height, ray, chi, mask, spectrum, modes, a);
        else if (sizeof(reduced_real) == 4)
            MG(pade_slice)(n, firstPol+pol, height*ray[3], ray[4], chi, cmp0,
                           ray, mask, spectrum, modes, a, b, u);
        else
            MG(slice)(n, firstPol+pol, height*ray[3], ray[4], limit, chi, cmp0,
                      ray, mask, spectrum, modes, a, b, u);

        for (int i = lane; i < n; i += lanes) {
            reduced_real b2 = mg_beta2(ray, modes[i]);
            v[i] = sqrt(fabs(b2))*(b2 < 0 ? cmpi1 : cmp1);
        }
        barrier(MG_FENCE);
        if (sizeof(reduced_real) == 4 && forward) {
            // Keep Y - normal I and beta intact. The seven work vectors
            // fit after beta in the direct solver's workspace even for n=2.
            if (MG(match_forward)(n, center, orders, reflect, ray, modes, selected,
                                  support ? support+2*pol*n : 0, output+pol*orders,
                                  a, b, u, v, v+n))
                continue;
            // Restore Y for the direct solve if the interface residual is large.
            for (int i = lane; i < n; i += lanes)
                a[i*n+i] += r2cmp(ray[0]);
            barrier(MG_FENCE);
        }
        // Match the lower face and solve for the returning wave.
        for (int p = lane; p < nn; p += lanes) {
            int i = p/n;
            reduced_complex load = support ? support[2*pol*n+i] : v[i];
            if (forward) {
                reduced_complex d = i == p%n ? load : cmp0;
                u[p] = d + a[p];
                w[p] = a[p] - d;
            } else {
                u[p] = prod_c(load-ref, a[p]) + (i == p%n ? load+ref : cmp0);
                w[p] = prod_c(ref-load, b[p]);
            }
        }
        barrier(MG_FENCE);
        MG(invert)(n, u, aux);
        if (forward) {
            MG(product)(n, w, b, v, 0, 0, 0);
            MG(product)(n, u, v, up, 0, 0, 0);
        } else
            MG(product)(n, u, w, up, 0, 0, 0);

        MG(product)(n, b, up, v, 0, 0, 0);
        for (int p = lane; p < nn; p += lanes) {
            int i = p/n;
            reduced_real b2 = mg_beta2(ray, modes[i]);
            reduced_complex beta = sqrt(fabs(b2))*(b2 < 0 ? cmpi1 : cmp1);
            if (forward) {
                reduced_complex d = i == p%n ? beta : cmp0;
                w[p] = d-a[p];
                a[p] += d;
            } else
                u[p] = prod_c(beta-ref, a[p]+v[p]) + (i == p%n ? beta+ref : cmp0);
        }
        barrier(MG_FENCE);
        if (forward) {
            MG(product)(n, w, v, u, 0, 0, 0);
            for (int p = lane; p < nn; p += lanes)
                u[p] += a[p];
            barrier(MG_FENCE);
        } else if (!reflect)
            MG(product)(n, a, up, v, 0, 0, 0);
        MG(invert)(n, u, aux);
        for (int j = lane; j < orders; j += lanes) {
            int i = selected[j];
            reduced_complex field = cmp0;
            for (int k = 0; k < n; ++k) {
                int p = i*n+k;
                reduced_complex boundary = reflect ?
                    (i == k ? cmp1 : cmp0)+v[p]+(forward ? cmp0 : a[p]) :
                    b[p]+up[p]+(forward ? cmp0 : v[p]);
                field += prod_c(boundary, u[k*n+center]);
            }
            if (support && !reflect)
                field = prod_c(field, support[(2*pol+1)*n+i]);
            output[pol*orders+j] = (2*ray[0])*field - (reflect && i == center ? cmp1 : cmp0);
        }
        barrier(MG_FENCE);
    }
}
