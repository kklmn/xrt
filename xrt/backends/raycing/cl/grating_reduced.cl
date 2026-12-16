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

// Match a copy of Y so the TE admittance remains available to start TM.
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

static inline void reduced_tm_updates(
        int n, int modeCount, reduced_complex chi,
        reduced_real tangent, reduced_real step,
        __global const reduced_real *land,
        __global const reduced_real *spectrum,
        __local reduced_complex *a, __local reduced_complex *y,
        __local reduced_complex *first, __local reduced_complex *second,
        __local reduced_complex *adj, __local reduced_complex *column)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int stride = 1 + 2*n;
    // The block sweep workspace is free while preparing H.
    __local reduced_complex *factors = column;
    for (int k = lane; k < modeCount; k += lanes) {
        reduced_complex c = chi*spectrum[k*stride];
        factors[k] = div_c(c, cmp1+c);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Replace A = D + chi*land by H = D + g^T diag(factors) g.
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex h = r2cmp(a[p].x - chi.x*land[p]);
        for (int k = 0; k < modeCount; ++k) {
            __global const reduced_real *u = spectrum + k*stride + 1;
            reduced_real gi = tangent*u[i] + step*u[n+i];
            reduced_real gj = tangent*u[j] + step*u[n+j];
            h += (gi*gj)*factors[k];
        }
        a[p] = h;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    reduced_complex zeta = div_c(chi, cmp1+chi);
    for (int iteration = 0; iteration < 2; ++iteration) {
        __local reduced_complex *inv = reduced_negative_inverse(
            y, n, first, second, adj, column);
        __local reduced_complex *tmp = (inv == first) ? second : first;
        // Right multiply -Y^-1 by M = I - zeta*land. For an in-place
        // product, stage eight rows in the two sweep buffers at a time.
        int compact = first == second;
        int tile = compact ? 8*n : n*n;
        __local reduced_complex *block = compact ? column : tmp;
        for (int start = 0; start < n*n; start += tile) {
            int length = min(tile, n*n-start);
            for (int p = lane; p < length; p += lanes) {
                int i = p/n, j = p%n;
                reduced_complex sum = cmp0;
                for (int k = 0; k < n; ++k)
                    sum += inv[start+i*n+k]*land[k*n+j];
                block[p] = inv[start+p] - prod_c(zeta, sum);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (compact) {
                for (int p = lane; p < length; p += lanes)
                    tmp[start+p] = block[p];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        // Average Y with the symmetric part of H Y^-1 M.
        for (int p = lane; p < n*n; p += lanes) {
            int i = p/n, j = p%n;
            reduced_complex sum = cmp0;
            for (int k = 0; k < n; ++k)
                sum += prod_c(a[i*n+k], tmp[k*n+j]) + prod_c(a[j*n+k], tmp[k*n+i]);
            y[p] = HALF*(y[p] - HALF*sum);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

static inline void reduced_root(
        int n, reduced_real gain,
        __local reduced_complex *a, __local reduced_complex *y,
        __local reduced_complex *first, __local reduced_complex *second,
        __local reduced_complex *adj, __local reduced_complex *column)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    // Frobenius scaling and outgoing square root, as in _admittance.
    for (int i = lane; i < n; i += lanes) {
        reduced_real sum = 0;
        for (int j = 0; j < n; ++j)
            sum += abs_c2(a[i*n+j]);
        first[i] = r2cmp(sum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    reduced_real norm2 = 0;
    for (int i = 0; i < n; ++i)
        norm2 += first[i].x;
    reduced_complex w = (cmp1+cmpi1)*sqrt(sqrt(norm2)/40);
    for (int p = lane; p < n*n; p += lanes)
        y[p] = HALF*(div_c(a[p], w) + (p/n == p%n ? w : cmp0));
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int step = 0; step < 4; ++step) {
        __local reduced_complex *inv = reduced_negative_inverse(
            y, n, first, second, adj, column);
        for (int p = lane; p < n*n; p += lanes) {
            int i = p/n, j = p%n;
            reduced_complex sum = cmp0;
            for (int k = 0; k < n; ++k)
                sum += prod_c(inv[i*n+k], a[k*n+j]) + prod_c(inv[j*n+k], a[k*n+i]);
            y[p] = HALF*(gain*y[p] - (HALF/gain)*sum);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        gain = ONE;
    }
}

static inline void reduced_amplitudes(
        int n, int physicalCount, int modeCount, int orderCount, int compact, reduced_real gain,
        __global const reduced_real *rays, reduced_complex chi,
        __global const int *selected,
        __global const reduced_real *land,
        __global const reduced_real *weights,
        __global reduced_complex *amplitudes,
        __local reduced_complex *work,
        int outputTE, __global const reduced_real *spectrum)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int aux = n-physicalCount, center = modeCount/2;
    __local reduced_complex *a = work;
    __local reduced_complex *y = a + n*n;
    __local reduced_complex *first = y + n*n;
    __local reduced_complex *second = compact ? first : first + n*n;
    // Vacuum consists of a physical diagonal and one dense auxiliary block.
    __local reduced_complex *vacuum = second + n*n;
    __local reduced_complex *adj = vacuum + physicalCount + aux*aux;
    __local reduced_complex *column = adj + 16;
    __local reduced_complex *beta = column;

    // Vacuum wave numbers in units of k, including evanescent harmonics.
    reduced_real normal = rays[0];
    reduced_real linear = rays[1], quadratic = rays[2];
    for (int j = lane; j < modeCount; j += lanes) {
        reduced_real m = j-center;
        reduced_real b2 = normal*normal + m*(linear + m*quadratic);
        reduced_real b = sqrt(fabs(b2));
        beta[j] = b2 < 0 ? cmpi1*b : cmp1*b;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Project diag(beta^2) for the propagation operator and diag(beta)
    // for the boundary match using the same real basis weights.
    for (int p = lane; p < n*n; p += lanes) {
        int i = p/n, j = p%n;
        reduced_complex b = cmp0;
        reduced_real b2 = 0;
        if (i >= physicalCount && j >= physicalCount) {
            int address = (i-physicalCount)*aux + j-physicalCount;
            for (int k = 0; k < modeCount; ++k) {
                reduced_real weight = weights[k*aux*aux + address];
                reduced_complex q = beta[k];
                b += weight*q;
                b2 += weight*(q.x*q.x - q.y*q.y);
            }
            vacuum[physicalCount+address] = b;
        } else if (i == j) {
            b = beta[center-i];
            b2 = b.x*b.x - b.y*b.y;
            vacuum[i] = b;
        }
        a[p] = chi*land[p] + r2cmp(b2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    reduced_root(n, gain, a, y, first, second, adj, column);

    if (outputTE) {
        reduced_match(n, physicalCount, orderCount, normal, y, vacuum,
                      first, second, adj, column, selected, amplitudes);
        amplitudes += orderCount;
    }
    if (spectrum) {
        reduced_tm_updates(n, modeCount, chi, rays[3], rays[4], land, spectrum,
                           a, y, first, second, adj, column);
        reduced_match(n, physicalCount, orderCount, normal, y, vacuum,
                      first, second, adj, column, selected, amplitudes);
    }
}

__kernel void get_amplitude_grating_reduced_te(
        const int n, const int physicalCount, const int modeCount,
        const int orderCount, const int compact, reduced_real gain,
        __global const reduced_real *rays,
        __global const reduced_complex *contrast,
        __global const int *selected,
        __global const reduced_real *land,
        __global const reduced_real *weights,
        __global reduced_complex *amplitudes,
        __local reduced_complex *work)
{
    int ray = get_group_id(0);
    reduced_amplitudes(n, physicalCount, modeCount, orderCount, compact, gain,
                       rays + 3*ray, contrast[ray], selected + ray*orderCount, land, weights,
                       amplitudes + ray*orderCount, work, 1, 0);
}

__kernel void get_amplitude_grating_reduced_sp(
        const int n, const int physicalCount, const int modeCount,
        const int orderCount, const int compact, reduced_real gain,
        const int polCount,
        __global const reduced_real *rays,
        __global const reduced_complex *contrast,
        __global const int *selected,
        __global const reduced_real *land,
        __global const reduced_real *weights,
        __global const reduced_real *spectrum,
        __global reduced_complex *amplitudes,
        __local reduced_complex *work)
{
    int ray = get_group_id(0);
    reduced_amplitudes(n, physicalCount, modeCount, orderCount, compact, gain,
                       rays + 5*ray, contrast[ray], selected + ray*orderCount, land, weights,
                       amplitudes + ray*orderCount*polCount, work, polCount == 2, spectrum);
}
