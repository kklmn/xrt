// Semi-infinite laminar grating. One work-group owns a ray. Physical
// orders 0, -1, ... precede the blocks of four auxiliary fields.
// All transposes are unconjugated because the centered mask is symmetric.

// Adjugate entry (i,j) of a 4x4 diagonal block. Cyclically ordering the
// three remaining rows or columns preserves the sign of the minor.
static inline reduced_complex reduced_adjugate(
        __local const reduced_complex *a, int n, int i, int j)
{
    int r = ((j+1)&3)*n, s = ((j+2)&3)*n, t = ((j+3)&3)*n;
    int x = (i+1)&3, y = (i+2)&3, z = (i+3)&3;
    reduced_complex dx = prod_c(a[s+y], a[t+z]) - prod_c(a[s+z], a[t+y]);
    reduced_complex dy = prod_c(a[s+z], a[t+x]) - prod_c(a[s+x], a[t+z]);
    reduced_complex dz = prod_c(a[s+x], a[t+y]) - prod_c(a[s+y], a[t+x]);
    reduced_complex cofactor = prod_c(a[r+x], dx) + prod_c(a[r+y], dy)
                             + prod_c(a[r+z], dz);
    return ((i+j)&1) ? -cofactor : cofactor;
}

// A symmetric block sweep replaces D by -D^-1, U by U D^-1 and the
// remaining submatrix by its Schur complement. Sweeping every diagonal
// block from the bottom up gives the negative inverse of the input.
// Normally alternate between two matrices. In the compact layout they
// alias, so save the four pivot rows before overwriting them.
static inline __local reduced_complex *reduced_negative_inverse(
        __local reduced_complex *input, int n,
        __local reduced_complex *first, __local reduced_complex *second,
        __local reduced_complex *adj, __local reduced_complex *column)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    __local reduced_complex *a = input;
    __local reduced_complex *inv = first;
    for (int k = n-4; k >= 0; k -= 4) {
        __local reduced_complex *rows = (first == second) ? column + 4*n : a + k*n;
        __local const reduced_complex *pivot = a + k*n+k;
        for (int p = lane; p < 16; p += lanes)
            adj[p] = reduced_adjugate(pivot, n, p/4, p%4);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int p = lane; p < 4*n; p += lanes) {
            if (first == second)
                rows[p] = a[k*n+p];
            int row = p/4, j = p%4;
            reduced_complex det = cmp0, entry = cmp0;
            for (int l = 0; l < 4; ++l) {
                det += prod_c(pivot[l], adj[4*l]);
                entry += prod_c(a[row*n+k+l], adj[4*l+j]);
            }
            if (row >= k && row < k+4)
                entry = -adj[4*(row-k)+j];
            column[p] = div_c(entry, det);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int p = lane; p < n*n; p += lanes) {
            int i = p/n, j = p%n;
            if (j >= k && j < k+4)
                inv[p] = column[4*i+j-k];
            else if (i >= k && i < k+4)
                inv[p] = column[4*j+i-k];
            else {
                reduced_complex entry = a[p];
                for (int l = 0; l < 4; ++l)
                    entry -= prod_c(column[4*i+l], rows[l*n+j]);
                inv[p] = entry;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        a = inv;
        inv = (inv == first) ? second : first;
    }
    return a;
}

// Match the outgoing admittance at the surface.
static inline void reduced_match(
        int n, int physicalCount, int orderCount, reduced_real normal,
        __local const reduced_complex *y, __local const reduced_complex *vacuum,
        __local reduced_complex *first, __local reduced_complex *second,
        __local reduced_complex *adj, __local reduced_complex *column,
        __global const int *selected, __global reduced_complex *amplitudes)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int aux = n-physicalCount;
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex entry = y[p];
        if (i >= physicalCount && j >= physicalCount)
            entry += vacuum[(i-physicalCount)*aux+j];
        else if (i == j)
            entry += vacuum[i];
        second[p] = entry;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __local reduced_complex *inv = reduced_negative_inverse(
        second, n, first, second, adj, column);
    for (int j = lane; j < orderCount; j += lanes) {
        int row = selected[j];
        amplitudes[j] = (-2*normal)*inv[row*n] - (row == 0 ? cmp1 : cmp0);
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
            // Signed Fourier terms can nearly cancel in an auxiliary
            // block at grazing incidence. Compensate the FP32 sum.
            reduced_complex sum = cmp0, correction = cmp0;
            for (int j = 0; j < modes; ++j) {
                reduced_complex term = weights[j*aux*aux+p-count]*beta[j];
                if (sizeof(reduced_real) == 4) {
                    term -= correction;
                    reduced_complex total = sum + term;
                    correction = (total - sum) - term;
                    sum = total;
                } else
                    sum += term;
            }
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

// With limited local memory the two roots and the inactive increment live
// in per-ray scratch. The sweeps and their matrix products stay local.
typedef struct {
    __local reduced_complex *values;
    __global reduced_complex *saved;
} reduced_root;

static inline reduced_complex root_get(reduced_root y, int p)
{
    return y.saved ? y.saved[p] : y.values[p];
}

static inline void root_set(reduced_root y, int p, reduced_complex value)
{
    if (y.saved) y.saved[p] = value;
    else y.values[p] = value;
}

static inline __local reduced_complex *root_inverse(
        reduced_root y, int n, __local reduced_complex *first,
        __local reduced_complex *second, __local reduced_complex *adj,
        __local reduced_complex *column)
{
    __local reduced_complex *input = y.values;
    if (y.saved) {
        for (int p = get_local_id(0); p < n*n; p += get_local_size(0))
            second[p] = y.saved[p];
        barrier(CLK_LOCAL_MEM_FENCE);
        input = second;
    }
    return reduced_negative_inverse(input, n, first, second, adj, column);
}

// Compact layout only. Exchange the active increment with the parked one.
static inline void root_swap(int n, __local reduced_complex *d,
                             __global reduced_complex *spare)
{
    for (int p = get_local_id(0); p < n*n; p += get_local_size(0)) {
        reduced_complex h = d[p];
        d[p] = spare[p];
        spare[p] = h;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

// Advance either polarization, keeping the negative inverse for reuse. Its upper
// triangle holds Dnew while the diagonal and lower triangle retain the inverse.
static inline void reduced_advance(
        int n, reduced_root y, __local reduced_complex *d, __local reduced_complex *inv,
        __local reduced_complex *tmp, __local reduced_complex *column, int keepInverse)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum += prod_c(inv[i*n+k], d[k*n+j]);
        tmp[p] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        if (i > j) continue;
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum += prod_c(d[i*n+k], tmp[k*n+j]);
        if (i == j) column[i] = HALF*sum;
        else inv[p] = HALF*sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex h = (i == j) ? column[i] : inv[min(i,j)*n+max(i,j)];
        root_set(y, p, root_get(y, p)+h);
        d[p] = h;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (!keepInverse) return;
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        if (i < j) inv[p] = inv[j*n+i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Newton-Schulz refinement of the reused inverse M.
// inv holds -M, so -(2M-MZM) = 2 inv + inv Z inv.
static inline void reduced_refine_inverse(
        int n, reduced_root z, __local reduced_complex *inv,
        __local reduced_complex *tmp, __local reduced_complex *column)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum += prod_c(root_get(z, i*n+k),inv[k*n+j]);
        tmp[p] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Complete a row before changing any of its entries.
    for (int r = 0; r < n; r += 8) {
        int length = min(8, n-r)*n;
        for (int p = lane; p < length; p += lanes) {
            int i = r+p/n, j = p%n;
            reduced_complex sum = 2*inv[i*n+j];
            for (int k = 0; k < n; ++k)
                sum += prod_c(inv[i*n+k], tmp[k*n+j]);
            column[p] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = lane; p < length; p += lanes)
            inv[r*n+p] = column[p];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// B = M D, followed by Dnew = -B^T (2D-ZB)/2. The difference from
// -D Z^-1 D/2 is quadratic in the residual D-ZB, even if M is imperfect.
static inline void reduced_advance_tm(
        int n, reduced_root z, __local reduced_complex *d, __local reduced_complex *inv,
        __local reduced_complex *b)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum -= prod_c(inv[i*n+k], d[k*n+j]);
        b[p] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex sum = 2*d[p];
        for (int k = 0; k < n; ++k)
            sum -= prod_c(root_get(z, i*n+k),b[k*n+j]);
        inv[p] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        if (i > j) continue;
        reduced_complex sum = cmp0;
        for (int k = 0; k < n; ++k)
            sum += prod_c(b[k*n+i], inv[k*n+j]);
        reduced_complex h = -HALF*sum;
        d[p] = h;
        root_set(z, p, root_get(z, p)+h);
        if (i != j) {
            d[j*n+i] = h;
            root_set(z, j*n+i, root_get(z, j*n+i)+h);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

// Specialize the shared code for TE-only and coupled calls on compilers
// that support the inlining hint. Other OpenCL compilers use plain inline.
#ifdef __has_attribute
#if __has_attribute(always_inline)
#define REDUCED_INLINE static inline __attribute__((always_inline))
#endif
#endif
#ifndef REDUCED_INLINE
#define REDUCED_INLINE static inline
#endif

// First two independent Newton steps. For TM, W = I - zeta*land,
// Z0 = (v W + H/v)/2. Thus Z0 W^-1 commutes with H W^-1.
// TE is the same construction with W = I and H = A.
REDUCED_INLINE void reduced_start(
        int n, int physical, int tm, reduced_complex v, reduced_real gain,
        reduced_complex zeta, __global const reduced_real *land, reduced_root z,
        __local reduced_complex *d, __local reduced_complex *first,
        __local reduced_complex *second, __local reduced_complex *adj,
        __local reduced_complex *column)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    for (int p = lane; p < n*n; p += lanes) {
        reduced_complex w = p/n == p%n ? cmp1 : cmp0;
        if (tm) w -= zeta*land[p];
        root_set(z, p, HALF*(div_c(d[p], v) + prod_c(v, w)));
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    __local reduced_complex *inv = root_inverse(z, n, first, second, adj, column);
    __local reduced_complex *tmp = inv == first ? second : first;

    // C = H Z0^-1 W/(2g). Away from the explicit diagonal use
    // H Z0^-1 W = 2vW - v^2 W Z0^-1 W to reduce complex products.
    if (tm) {
        for (int p = lane; p < n*n; p += lanes) {
            int i = p/n, j = p%n;
            reduced_complex sum = cmp0;
            for (int k = 0; k < n; ++k)
                sum += inv[i*n+k]*land[k*n+j];
            tmp[p] = inv[p] - prod_c(zeta, sum);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        if (i > j) continue;
        reduced_complex sum = cmp0;
        if (i == j && i < physical) {
            // Direct evaluation avoids subtracting two nearly equal terms.
            __local reduced_complex *right = tm ? tmp : inv;
            for (int k = 0; k < n; ++k)
                sum += prod_c(d[i*n+k], right[k*n+j]);
            column[i] = -(HALF/gain)*sum;
        } else if (tm) {
            for (int k = 0; k < n; ++k)
                sum += land[i*n+k]*tmp[k*n+j];
            reduced_complex wc = tmp[p] - prod_c(zeta, sum);
            reduced_complex w = (i == j ? cmp1 : cmp0) - zeta*land[p];
            inv[p] = (prod_c(v, w) + HALF*prod_c(sqr_c(v), wc))/gain;
        } else {
            reduced_complex s = HALF*(inv[p] + inv[j*n+i]);
            tmp[p] = ((i == j ? v : cmp0) + HALF*prod_c(sqr_c(v), s))/gain;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __local reduced_complex *upper = tm ? inv : tmp;
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex c = i == j && i < physical ? column[i] :
                            upper[min(i,j)*n+max(i,j)];
        reduced_complex halfX = (HALF*gain)*root_get(z, p);
        root_set(z, p, halfX+c);
        d[p] = c-halfX;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    inv = root_inverse(z, n, first, second, adj, column);
    tmp = inv == first ? second : first;
    reduced_advance(n, z, d, inv, tmp, column, 0);
}

// Load the projected vacuum diagonal D, form A and compute the common
// initial scale. The projected Gershgorin disks guard against an omitted
// near-zero harmonic setting an unnecessarily wide interval.
REDUCED_INLINE void reduced_roots(
        int n, int physical, int modes, int compact, reduced_real minRatio,
        reduced_real incident, reduced_complex chi, __global const reduced_real *rays,
        __global const reduced_real *land, __global const reduced_real *spectrum,
        __local const reduced_complex *projected, __local reduced_complex *work,
        __local reduced_complex *adj, __local reduced_complex *column,
        __global reduced_complex *saved)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int nn = n*n, aux = n-physical;
    // Full layout     [dy, sweep1, sweep2, Y, Z, dz]
    // Compact layout  [active increment, sweep1, sweep2] and scratch
    //                 [Y, parked increment, Z]. TE alone ends at Y.
    __local reduced_complex *dy = work, *first = dy+nn, *second = first+nn;
    __local reduced_complex *dz = compact || !spectrum ? dy : work+5*nn;
    reduced_root y = {compact ? 0 : work+3*nn, compact ? saved : 0};
    reduced_root z = {compact || !spectrum ? 0 : work+4*nn,
                      compact && spectrum ? saved+2*nn : 0};
    for (int p = lane; p < nn; p += lanes) {
        dy[p] = layer_entry(p/n, p%n, physical, aux, projected) + chi*land[p];
        if (p == 0) dy[p].x = incident;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    reduced_real normal = rays[0];
    for (int i = lane; i < n; i += lanes) {
        reduced_real sum = 0, distance = 0, low = MAXFLOAT;
        for (int j = 0; j < n; ++j) {
            reduced_real a2 = abs_c2(dy[i*n+j]);
            sum += a2;
            distance += i == j ? sqrt(a2) : -sqrt(a2);
        }
        for (int k = i; k < modes; k += n) {
            reduced_real m = k-modes/2;
            reduced_real d = normal*normal + m*(rays[1]+m*rays[2]);
            reduced_complex diag = r2cmp(d) + chi*land[0];
            if (k == modes/2) diag.x = incident;
            low = fmin(low, abs_c2(diag));
        }
        first[i] = (reduced_complex)(sum, low);
        first[n+i] = r2cmp(distance);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    reduced_real norm2 = 0, low = MAXFLOAT, bound = MAXFLOAT;
    for (int i = 0; i < n; ++i) {
        norm2 += first[i].x;
        low = fmin(low, first[i].y);
        bound = fmin(bound, first[n+i].x);
    }
    if (bound > 0) low = fmax(low, bound*bound);
    reduced_real ratio = low > 0 ? fmax(minRatio, cbrt(HALF*norm2/low)) : minRatio;
    reduced_real gain = sqrt(2*sqrt(2*ratio)/(1+ratio));
    reduced_complex v = (cmp1+cmpi1)*sqrt(sqrt(norm2)/(2*ratio));
    reduced_start(n, physical, 0, v, gain, cmp0, land, y, dy, first, second, adj, column);

    if (spectrum) {
        if (compact)
            for (int p = lane; p < nn; p += lanes)
                saved[nn+p] = dy[p];
        int stride = 1 + 2*n;
        for (int k = lane; k < modes; k += lanes) {
            reduced_complex c = chi*spectrum[k*stride];
            column[k] = div_c(c, cmp1+c);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        // H = D + G^T diag(c/(1+c)) G. For H00 separate the linear
        // term in chi to preserve the compensated incident diagonal.
        for (int p = lane; p < nn; p += lanes) {
            int i = p/n, j = p%n;
            reduced_complex h = layer_entry(i, j, physical, aux, projected);
            if (p == 0) {
                reduced_complex tail = cmp0;
                for (int k = 0; k < modes; ++k) {
                    reduced_real u = spectrum[k*stride+1];
                    tail += (u*u*spectrum[k*stride])*column[k];
                }
                h = (reduced_complex)(incident, chi.y*land[0])
                    - (normal*normal*land[0])*chi - (rays[3]*rays[3])*prod_c(chi, tail);
            } else {
                for (int k = 0; k < modes; ++k) {
                    __global const reduced_real *u = spectrum + k*stride + 1;
                    reduced_real gi = rays[3]*u[i] + rays[4]*u[n+i];
                    reduced_real gj = rays[3]*u[j] + rays[4]*u[n+j];
                    h += (gi*gj)*column[k];
                }
            }
            dz[p] = h;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        reduced_start(n, physical, 1, v, gain, div_c(chi, cmp1+chi),
                      land, z, dz, first, second, adj, column);
    }

    for (int j = 2; j < 4; ++j) {
        if (compact && spectrum) root_swap(n, dy, saved+nn);
        __local reduced_complex *inv = root_inverse(y, n, first, second, adj, column);
        __local reduced_complex *tmp = inv == first ? second : first;
        reduced_advance(n, y, dy, inv, tmp, column, spectrum != 0);
        if (spectrum) {
            if (compact) root_swap(n, dz, saved+nn);
            reduced_refine_inverse(n, z, inv, tmp, column);
            reduced_advance_tm(n, z, dz, inv, tmp);
        }
    }
}

REDUCED_INLINE void reduced_amplitudes(
        int n, int physical, int modes, int orders, int compact, reduced_real minRatio,
        __global const reduced_real *rays, reduced_complex chi, __global const int *selected,
        __global const reduced_real *land, __global const reduced_real *weights,
        __global reduced_complex *amplitudes, __local reduced_complex *work,
        __global reduced_complex *saved, int outputTE, __global const reduced_real *spectrum)
{
    int nn = n*n, aux = n-physical;
    int roots = spectrum ? 3 : 1;
    if (compact) saved += get_group_id(0)*roots*nn;
    __local reduced_complex *first = work+nn, *second = first+nn;
    __local reduced_complex *projected = work+(compact ? 3 : 3+roots)*nn;
    __local reduced_complex *adj = projected+physical+aux*aux;
    __local reduced_complex *column = adj+16;
    layer_project(physical, aux, modes, 1, rays, weights, cmp0, column, projected);
    reduced_roots(n, physical, modes, compact, minRatio, rays[spectrum ? 5 : 3],
                  chi, rays, land, spectrum, projected, work, adj, column, saved);
    layer_project(physical, aux, modes, 0, rays, weights, cmp0, column, projected);

    for (int tm = !outputTE; tm <= (spectrum != 0); ++tm) {
        __local reduced_complex *root = work;
        if (compact) {
            for (int p = get_local_id(0); p < nn; p += get_local_size(0))
                root[p] = saved[2*tm*nn+p];
            barrier(CLK_LOCAL_MEM_FENCE);
        } else
            root = work+(3+tm)*nn;
        reduced_match(n, physical, orders, rays[0], root, projected, first, second,
                      adj, column, selected, amplitudes);
        amplitudes += orders;
    }
}

#undef REDUCED_INLINE

__kernel void get_amplitude_grating_reduced_te(
        const int n, const int physicalCount, const int modeCount,
        const int orderCount, const int compact, reduced_real minRatio,
        __global const reduced_real *rays,
        __global const reduced_complex *contrast,
        __global const int *selected,
        __global const reduced_real *land,
        __global const reduced_real *weights,
        __global reduced_complex *amplitudes,
        __global reduced_complex *saved, __local reduced_complex *work)
{
    int ray = get_group_id(0);
    reduced_amplitudes(n, physicalCount, modeCount, orderCount, compact, minRatio,
                       rays + 4*ray, contrast[ray], selected + ray*orderCount, land, weights,
                       amplitudes + ray*orderCount, work, saved, 1, 0);
}

__kernel void get_amplitude_grating_reduced_sp(
        const int n, const int physicalCount, const int modeCount,
        const int orderCount, const int compact, reduced_real minRatio,
        const int polCount,
        __global const reduced_real *rays,
        __global const reduced_complex *contrast,
        __global const int *selected,
        __global const reduced_real *land,
        __global const reduced_real *weights,
        __global const reduced_real *spectrum,
        __global reduced_complex *amplitudes,
        __global reduced_complex *saved, __local reduced_complex *work)
{
    int ray = get_group_id(0);
    reduced_amplitudes(n, physicalCount, modeCount, orderCount, compact, minRatio,
                       rays + 6*ray, contrast[ray], selected + ray*orderCount, land, weights,
                       amplitudes + ray*orderCount*polCount, work, saved, polCount == 2, spectrum);
}
