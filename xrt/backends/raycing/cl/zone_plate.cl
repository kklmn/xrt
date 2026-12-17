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

// Near normal incidence compute Q/normal - I, then apply the vacuum
// carrier supplied by the host. Return admittance Y in a and propagation P in b.
static void MG(forward)(
        int n, int tm, reduced_real height, __global const reduced_real *ray,
        reduced_complex chi, __global const reduced_real *mask,
        __global const reduced_real *spectrum, MG_MEM reduced_complex *a)
{
    int nn = n*n, lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *b = a+nn, *residual = b+nn, *root = residual+nn;
    MG_MEM reduced_complex *temp = root+nn, *prop = temp+nn, *aux = prop+nn;
    reduced_real normal = ray[0];
    if (tm) {
        for (int i = lane; i < n; i += lanes) {
            reduced_complex f = spectrum[i]*chi;
            aux[i] = div_c(f, cmp1+f);
            aux[n+i] = div_c(f, cmp1+chi-f);
        }
        barrier(MG_FENCE);
    }
    for (int p = lane; p < nn; p += lanes) {
        int i = p/n, j = p%n;
        reduced_real shift = (i-n/2)*ray[2];
        reduced_complex h = i == j ? r2cmp(-shift*(2*ray[1]+shift)) : cmp0;
        if (tm) {
            reduced_complex s = cmp0, u = cmp0;
            for (int m = 0; m < n; ++m) {
                reduced_real w = spectrum[n+i*n+m]*spectrum[n+j*n+m];
                s += w*aux[m];
                u += w*aux[n+m];
            }
            a[p] = h + (ray[1]+shift)*(ray[1]+(j-n/2)*ray[2])*s;
            b[p] = u;
        } else
            residual[p] = (h+mask[p]*chi)/(normal*normal);
    }
    barrier(MG_FENCE);
    if (tm) {
        MG(product)(n, b, a, residual, 0, 0, 0);
        for (int p = lane; p < nn; p += lanes)
            residual[p] = b[p] + (a[p]+residual[p])/(normal*normal);
        barrier(MG_FENCE);
    }
    MG(series)(n, 1, (int)ray[7], residual, root, temp, prop);
    int steps = (int)ray[8];
    reduced_real length = ldexp(height*ray[3]*normal, -steps);
    for (int p = lane; p < nn; p += lanes) {
        reduced_complex id = p/n == p%n ? cmp1 : cmp0;
        residual[p] = prod_c(cmpi1*length, root[p]);
        temp[p] = normal*(id+root[p]);
        if (tm)
            b[p] = id-mask[p]*div_c(chi, cmp1+chi);
        else
            a[p] = temp[p];
    }
    barrier(MG_FENCE);
    if (tm)
        MG(product)(n, b, temp, a, 0, 0, 0);

    MG(series)(n, 0, sizeof(reduced_real) == 4 ? 6 : 10, residual, b, temp, prop);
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

// Match the patterned slab to a uniform membrane (or directly to vacuum).
// Solve for the wave returning from below and eliminate it at the entrance.
// In the near-normal basis a,b are Y,P. In the general scattering basis
// they are the reflected and transmitted fields at reference admittance ref.
static void MG(binary)(
        int n, reduced_real height, int orders, int firstPol, int pols, int reflect,
        reduced_real limit, __global const reduced_real *ray, reduced_complex chi,
        __global const int *selected, __global const reduced_complex *support,
        __global const reduced_real *mask, __global const reduced_real *spectrum,
        __global reduced_complex *output, MG_MEM reduced_complex *a)
{
    int nn = n*n, lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *b = a+nn, *u = b+nn, *v = u+nn;
    MG_MEM reduced_complex *w = v+nn, *up = w+nn, *aux = up+nn;
    int forward = ray[7] > 0;
    reduced_complex ref = r2cmp(ray[4]);
    for (int pol = 0; pol < pols; ++pol) {
        if (forward)
            MG(forward)(n, firstPol+pol, height, ray, chi, mask, spectrum, a);
        else
            MG(slice)(n, firstPol+pol, height*ray[3], ray[4], limit, chi, cmp0,
                      ray, mask, spectrum, a, b, u);

        for (int i = lane; i < n; i += lanes) {
            reduced_real b2 = mg_beta2(ray, i-n/2);
            v[i] = sqrt(fabs(b2))*(b2 < 0 ? cmpi1 : cmp1);
        }
        barrier(MG_FENCE);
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
            reduced_real b2 = mg_beta2(ray, i-n/2);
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
                field += prod_c(boundary, u[k*n+n/2]);
            }
            if (support && !reflect)
                field = prod_c(field, support[(2*pol+1)*n+i]);
            output[pol*orders+j] = (2*ray[0])*field - (reflect && i == n/2 ? cmp1 : cmp0);
        }
        barrier(MG_FENCE);
    }
}
