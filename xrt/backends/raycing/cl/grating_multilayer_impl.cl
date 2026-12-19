// Compiled for both local and global workspace by grating_multilayer.cl.
// One group per ray. All products are row-major. Transposes never conjugate.
static inline void MG(product)(int n, MG_MEM const reduced_complex *a,
                               MG_MEM const reduced_complex *b,
                               MG_MEM reduced_complex *out,
                               int transposeA, int transposeB, int complement)
{
    for (int p = get_local_id(0); p < n*n; p += get_local_size(0)) {
        int i = p/n, j = p%n;
        reduced_complex s = cmp0;
        for (int k = 0; k < n; ++k)
            s += prod_c(a[transposeA ? k*n+i : i*n+k], b[transposeB ? j*n+k : k*n+j]);
        out[p] = complement ? (i == j ? cmp1 : cmp0) - s : s;
    }
    barrier(MG_FENCE);
}

// In-place Gauss-Jordan sweep with partial pivoting. Save the pivot row
// and column before each update, then undo row exchanges on inverse columns.
static inline void MG(invert)(int n, MG_MEM reduced_complex *a,
                              MG_MEM reduced_complex *scratch)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *row = scratch, *col = row+n, *swaps = col+n;
    for (int k = 0; k < n; ++k) {
        if (lane == 0) {
            int pivot = k;
            reduced_real biggest = abs_c2(a[k*n+k]);
            for (int i = k+1; i < n; ++i) {
                reduced_real size = abs_c2(a[i*n+k]);
                if (size > biggest) {
                    biggest = size;
                    pivot = i;
                }
            }
            swaps[k] = r2cmp((reduced_real)pivot);
        }
        barrier(MG_FENCE);
        int pivot = (int)swaps[k].x;
        for (int j = lane; j < n; j += lanes) {
            row[j] = a[pivot*n+j];
            col[j] = a[(j == pivot ? k : j)*n+k];
        }
        barrier(MG_FENCE);
        reduced_complex reciprocal = rec_c(row[k]);
        for (int p = lane; p < n*n; p += lanes) {
            int i = p/n, j = p%n;
            reduced_complex v = prod_c(col[i], reciprocal);
            if (i == k) {
                // Preserve the old kth row until the exchange is complete.
                if (pivot != k && j != k)
                    a[pivot*n+j] = a[p] - prod_c(col[pivot], prod_c(row[j], reciprocal));
                a[p] = j == k ? reciprocal : prod_c(row[j], reciprocal);
            } else if (j == k)
                a[p] = -v;
            else if (i != pivot)
                a[p] -= prod_c(v, row[j]);
        }
        barrier(MG_FENCE);
    }
    for (int i = lane; i < n; i += lanes)
        for (int k = n-1; k >= 0; --k) {
            int pivot = (int)swaps[k].x;
            reduced_complex v = a[i*n+k];
            a[i*n+k] = a[i*n+pivot];
            a[i*n+pivot] = v;
        }
    barrier(MG_FENCE);
}

// Join an upper slab (a,b,c) to a lower cell (d,e,f), overwriting the
// lower cell. All three inputs can alias the outputs during cell doubling.
static void MG(join)(int n, MG_MEM const reduced_complex *a,
                     MG_MEM const reduced_complex *b, MG_MEM const reduced_complex *c,
                     MG_MEM reduced_complex *d, MG_MEM reduced_complex *e,
                     MG_MEM reduced_complex *f, MG_MEM reduced_complex *work)
{
    int nn = n*n;
    MG_MEM reduced_complex *u = work, *v = u+nn, *w = v+nn, *x = w+nn;
    MG(product)(n, d, c, u, 0, 0, 1);
    MG(invert)(n, u, x+nn);
    MG(product)(n, b, u, v, 0, 0, 0);
    MG(product)(n, v, d, w, 0, 0, 0);
    MG(product)(n, w, b, x, 0, 1, 0);
    MG(product)(n, u, e, v, 0, 0, 0);
    MG(product)(n, c, v, w, 0, 0, 0);
    MG(product)(n, e, w, u, 1, 0, 0);
    MG(product)(n, b, v, w, 0, 0, 0);
    for (int p = get_local_id(0); p < nn; p += get_local_size(0)) {
        int q = (p%n)*n+p/n;
        d[p] = a[p] + HALF*(x[p]+x[q]);
        e[p] = w[p];
        f[p] += HALF*(u[p]+u[q]);
    }
    barrier(MG_FENCE);
}

static void MG(load)(int n, MG_MEM reduced_complex *y, MG_MEM const reduced_complex *a,
                     MG_MEM const reduced_complex *b, MG_MEM const reduced_complex *c,
                     MG_MEM reduced_complex *work, MG_MEM reduced_complex *through)
{
    int nn = n*n;
    MG_MEM reduced_complex *u = work, *v = u+nn, *w = v+nn;
    MG(product)(n, y, c, u, 0, 0, 1);
    MG(invert)(n, u, work+4*nn);
    MG(product)(n, b, u, v, 0, 0, 0);
    // Store transmission transposed. v is already the transpose of the
    // downward propagator, including the interfacial multiple reflections.
    if (through) {
        MG(product)(n, v, through, w, 0, 0, 0);
        for (int p = get_local_id(0); p < nn; p += get_local_size(0))
            through[p] = w[p];
        barrier(MG_FENCE);
    }
    MG(product)(n, v, y, w, 0, 0, 0);
    MG(product)(n, w, b, v, 0, 1, 0);
    for (int p = get_local_id(0); p < nn; p += get_local_size(0))
        y[p] = a[p] + HALF*(v[p]+v[(p%n)*n+p/n]);
    barrier(MG_FENCE);
}

// Assemble H and U. The forward solver removes the vacuum carrier first
// and needs H - normal^2 I and U - I directly, especially in FP32.
// Zone plates supply their mode frequencies. Only the cosine basis starts
// at zero and needs a separate odd spectrum between the TM derivatives.
static inline void MG(operators)(
        int n, int tm, int forward, reduced_complex land, reduced_complex groove,
        __global const reduced_real *ray, __global const reduced_real *mask,
        __global const reduced_real *spectrum, __global const reduced_real *modes,
        MG_MEM reduced_complex *h, MG_MEM reduced_complex *u, MG_MEM reduced_complex *aux)
{
    int lane = get_local_id(0), lanes = get_local_size(0), nn = n*n;
    reduced_complex delta = land-groove;
    int paired = modes && modes[0] == 0;
    __global const reduced_real *deriv = tm && paired ? spectrum+n+nn : spectrum;
    if (tm) {
        // Store the eigenvalues of I-epsilon^-1 and U-I without subtracting
        // nearly equal permittivities. The real eigenvectors follow them.
        for (int i = lane; i < n; i += lanes) {
            reduced_complex f = groove + spectrum[i]*delta;
            reduced_complex g = groove + deriv[i]*delta;
            aux[i] = div_c(g, cmp1+g);
            aux[n+i] = div_c(f + prod_c(land, groove), cmp1+land-spectrum[i]*delta);
        }
        barrier(MG_FENCE);
    }
    for (int p = lane; p < nn; p += lanes) {
        int i = p/n, j = p%n;
        reduced_real shift = (modes ? modes[i] : i-n/2)*ray[2];
        reduced_real base = forward ? 0 : ray[0]*ray[0];
        reduced_complex v = i == j ? r2cmp(base-shift*(2*ray[1]+shift)) : cmp0;
        if (tm) {
            reduced_complex s = cmp0, t = cmp0;
            for (int m = 0; m < n; ++m) {
                s += (deriv[n+i*n+m]*deriv[n+j*n+m])*aux[m];
                t += (spectrum[n+i*n+m]*spectrum[n+j*n+m])*aux[n+m];
            }
            reduced_real other = (modes ? modes[j] : j-n/2)*ray[2];
            v += (ray[1]+shift)*(ray[1]+other)*s;
            u[p] = (!forward && i == j ? cmp1 : cmp0) + t;
        } else
            v += (i == j ? groove : cmp0) + mask[p]*delta;
        h[p] = v;
    }
    barrier(MG_FENCE);
}

// Form Q^2 = U H (U = I for TE) and bound the initial slice by
// x*sqrt(||Q^2||_inf) <= limit. The bound depends on the approximation.
static inline int MG(slice_steps)(
        int n, int tm, reduced_real length, reduced_real limit,
        MG_MEM reduced_complex *h, MG_MEM reduced_complex *u,
        MG_MEM reduced_complex *z, MG_MEM reduced_complex *aux)
{
    int lane = get_local_id(0), lanes = get_local_size(0), nn = n*n;
    if (tm)
        MG(product)(n, u, h, z, 0, 0, 0);
    else {
        for (int p = lane; p < nn; p += lanes)
            z[p] = h[p];
        barrier(MG_FENCE);
    }
    for (int i = lane; i < n; i += lanes) {
        reduced_real sum = 0;
        for (int j = 0; j < n; ++j)
            sum += abs_c(z[i*n+j]);
        aux[i] = r2cmp(sum);
    }
    barrier(MG_FENCE);
    reduced_real norm = 0;
    for (int i = 0; i < n; ++i)
        norm = fmax(norm, aux[i].x);
    return (int)ceil(log2(fmax(ONE, length*sqrt(norm)/limit)));
}

static inline void MG(double_slab)(int n, int steps, MG_MEM reduced_complex *a,
                                   MG_MEM reduced_complex *b, MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0), nn = n*n;
    MG_MEM reduced_complex *h = work, *u = h+nn, *z = u+nn, *k = z+nn;
    MG_MEM reduced_complex *aux = k+nn;
    for (int step = 0; step < steps; ++step) {
        MG(product)(n, a, a, h, 0, 0, 1);
        MG(invert)(n, h, aux);
        MG(product)(n, b, h, u, 0, 0, 0);
        MG(product)(n, u, a, z, 0, 0, 0);
        MG(product)(n, z, b, h, 0, 0, 0);
        MG(product)(n, u, b, k, 0, 0, 0);
        for (int p = lane; p < nn; p += lanes) {
            int q = (p%n)*n+p/n;
            a[p] += HALF*(h[p]+h[q]);
            b[p] = HALF*(k[p]+k[q]);
        }
        barrier(MG_FENCE);
    }
}

// FP64 Taylor slab, as in grating_multilayer._slice.
static void MG(slice)(int n, int tm, reduced_real length, reduced_real ref,
                      reduced_real limit,
                      reduced_complex land, reduced_complex groove,
                      __global const reduced_real *ray, __global const reduced_real *mask,
                      __global const reduced_real *spectrum, __global const reduced_real *modes,
                      MG_MEM reduced_complex *a, MG_MEM reduced_complex *b,
                      MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0), nn = n*n;
    MG_MEM reduced_complex *h = work, *u = h+nn, *z = u+nn, *k = z+nn;
    MG_MEM reduced_complex *aux = k+nn;
    MG(operators)(n, tm, 0, land, groove, ray, mask, spectrum, modes, h, u, aux);
    int steps = MG(slice_steps)(n, tm, length, limit, h, u, z, aux);
    reduced_real x = ldexp(length, -steps);
    for (int p = lane; p < nn; p += lanes) {
        z[p] *= x*x;
        k[p] = z[p]*mg_tangent[7];
    }
    barrier(MG_FENCE);
    for (int j = 6; j >= 1; --j) {
        MG_MEM reduced_complex *src = (j & 1) ? a : k;
        MG_MEM reduced_complex *dst = (j & 1) ? k : a;
        MG(product)(n, z, src, dst, 0, 0, 0);
        for (int p = lane; p < nn; p += lanes)
            dst[p] += z[p]*mg_tangent[j];
        barrier(MG_FENCE);
    }
    for (int i = lane; i < n; i += lanes)
        k[i*n+i] += cmp1;
    barrier(MG_FENCE);
    MG(product)(n, h, k, a, 0, 0, 0);
    if (tm)
        MG(product)(n, k, u, b, 0, 0, 0);
    for (int p = lane; p < nn; p += lanes) {
        reduced_complex id = p/n == p%n ? cmp1 : cmp0;
        a[p] = id - prod_c(cmpi1*(HALF*x/ref), a[p]);
        b[p] = id - prod_c(cmpi1*(HALF*x*ref), tm ? b[p] : k[p]);
    }
    barrier(MG_FENCE);
    MG(invert)(n, a, aux);
    MG(invert)(n, b, aux);
    for (int p = lane; p < nn; p += lanes) {
        reduced_complex even = a[p], odd = b[p];
        a[p] = even-odd;
        b[p] = even+odd - (p/n == p%n ? cmp1 : cmp0);
    }
    barrier(MG_FENCE);
    MG(double_slab)(n, steps, a, b, work);
}

// Inline the FP32 slab so the compiler can specialize the operators for
// explicit zone-plate modes or the implicit multilayer harmonics -N..N.
REDUCED_INLINE void MG(pade_slice)(
        int n, int tm, reduced_real length, reduced_real ref,
        reduced_complex land, reduced_complex groove,
        __global const reduced_real *ray, __global const reduced_real *mask,
        __global const reduced_real *spectrum, __global const reduced_real *modes,
        MG_MEM reduced_complex *a, MG_MEM reduced_complex *b, MG_MEM reduced_complex *work)
{
    int lane = get_local_id(0), lanes = get_local_size(0), nn = n*n;
    MG_MEM reduced_complex *h = work, *u = h+nn, *z = u+nn, *k = z+nn;
    MG_MEM reduced_complex *aux = k+nn;
    MG(operators)(n, tm, 0, land, groove, ray, mask, spectrum, modes, h, u, aux);
    // At phase 5 the leading scalar Pade error is about 3.2e-9.
    int steps = MG(slice_steps)(n, tm, length, 5, h, u, z, aux);
    reduced_real x = ldexp(length, -steps);

    // Diagonal [9/9] Pade of the full layer exponential, split into
    // even C(Z) and normalized odd S(Z), Z = x^2 U H. Never invert C.
    for (int p = lane; p < nn; p += lanes)
        z[p] *= x*x;
    barrier(MG_FENCE);
    MG(product)(n, z, z, k, 0, 0, 0);
    MG(product)(n, k, z, a, 0, 0, 0);
    MG(product)(n, k, k, b, 0, 0, 0);
    for (int p = lane; p < nn; p += lanes) {
        reduced_complex id = p/n == p%n ? cmp1 : cmp0;
        reduced_complex co = id - (2.f/17)*z[p] + (7.f/4080)*k[p]
            - (1.f/159120)*a[p] + (1.f/196035840)*b[p];
        reduced_complex si = id - (7.f/204)*z[p] + (1.f/4080)*k[p]
            - (1.f/2227680)*a[p] + (1.f/8821612800.f)*b[p];
        a[p] = si;
        b[p] = co;
    }
    barrier(MG_FENCE);
    MG(product)(n, h, a, k, 0, 0, 0);
    if (tm)
        MG(product)(n, a, u, z, 0, 0, 0);
    // C(HU) = C(UH)^T for reciprocal media. Order matters for TM.
    for (int p = lane; p < nn; p += lanes) {
        int q = (p%n)*n+p/n;
        h[p] = b[p] - prod_c(cmpi1*(HALF*x/ref), k[p]);
        u[p] = b[q] - prod_c(cmpi1*(HALF*x*ref), tm ? z[p] : a[p]);
    }
    barrier(MG_FENCE);
    MG(invert)(n, h, aux);
    MG(invert)(n, u, aux);
    MG(product)(n, b, h, k, 0, 0, 0);
    MG(product)(n, b, u, z, 1, 0, 0);
    for (int p = lane; p < nn; p += lanes) {
        a[p] = k[p] - z[p];
        b[p] = k[p] + z[p] - (p/n == p%n ? cmp1 : cmp0);
    }
    barrier(MG_FENCE);
    MG(double_slab)(n, steps, a, b, work);
}

#include "zone_plate.cl"

static void MG(solve)(
        int n, int layers, int orders, int firstPol, int pols, reduced_real limit,
        __global const reduced_real *ray, __global const reduced_complex *chi,
        __global const int *selected, __global const reduced_real *widths,
        __global const int *plan, __global const reduced_real *mask,
        __global const reduced_real *spectrum, __global const reduced_complex *support,
        int transmit, __global reduced_complex *output,
        MG_MEM reduced_complex *y)
{
    int nn = n*n, lane = get_local_id(0), lanes = get_local_size(0);
    MG_MEM reduced_complex *a = y+nn, *b = a+nn, *c = b+nn;
    MG_MEM reduced_complex *r = c+nn, *t = r+nn;
    MG_MEM reduced_complex *through = transmit ? t+nn : 0;
    MG_MEM reduced_complex *work = t+(1+transmit)*nn;
    reduced_real ref = ray[4];
    for (int pol = 0; pol < pols; ++pol) {
        int tm = firstPol+pol;
        for (int p = lane; p < nn; p += lanes) {
            reduced_complex entry = cmp0;
            if (p/n == p%n) {
                reduced_complex sub;
                if (support)
                    sub = support[2*pol*n+p/n];
                else {
                    sub = sqrt_c(chi[1]+r2cmp(mg_beta2(ray, p/n-n/2)));
                    if (sub.y < 0)
                        sub = -sub;
                    if (tm)
                        sub = div_c(sub, cmp1+chi[1]);
                }
                entry = div_c(r2cmp(ref)-sub, r2cmp(ref)+sub);
            }
            y[p] = entry;
            if (transmit)
                through[p] = p/n == p%n ?
                    prod_c(cmp1+entry, support[(2*pol+1)*n+p/n]) : cmp0;
        }
        barrier(MG_FENCE);
        int newCell = 1;
        for (int j = 0; j < layers; ++j) {
            reduced_real length = widths[j]*ray[3];
            reduced_complex land = chi[plan[3*j]], groove = chi[plan[3*j+1]];
            if (sizeof(reduced_real) == 4)
                MG(pade_slice)(n, tm, length, ref, land, groove, ray, mask, spectrum,
                               0, r, t, work);
            else
                MG(slice)(n, tm, length, ref, limit, land, groove, ray, mask, spectrum,
                          0, r, t, work);
            if (newCell) {
                for (int p = lane; p < nn; p += lanes) {
                    a[p] = c[p] = r[p];
                    b[p] = t[p];
                }
                barrier(MG_FENCE);
            } else
                MG(join)(n, r, t, r, a, b, c, work);

            int repeat = plan[3*j+2];
            newCell = repeat != 0;
            while (repeat) {
                if (repeat & 1)
                    MG(load)(n, y, a, b, c, work, through);
                repeat >>= 1;
                if (repeat)
                    MG(join)(n, a, b, c, a, b, c, work);
            }
        }

        // Illuminate the central harmonic. Only return requested orders.
        for (int p = lane; p < nn; p += lanes) {
            int i = p/n;
            reduced_real b2 = mg_beta2(ray, i-n/2);
            reduced_complex beta = sqrt(fabs(b2))*(b2 < 0 ? cmpi1 : cmp1);
            a[p] = prod_c(beta-r2cmp(ref), y[p]);
            if (i == p%n)
                a[p] += beta+r2cmp(ref);
        }
        barrier(MG_FENCE);
        MG(invert)(n, a, work);
        for (int j = lane; j < orders; j += lanes) {
            int i = selected[j];
            reduced_complex v = transmit ? cmp0 : a[i*n+n/2];
            for (int k = 0; k < n; ++k)
                v += prod_c(transmit ? through[k*n+i] : y[i*n+k], a[k*n+n/2]);
            output[pol*orders+j] = (2*ray[0])*v - (!transmit && i == n/2 ? cmp1 : cmp0);
        }
        barrier(MG_FENCE);
    }
}
