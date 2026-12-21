// Reduced C-method for a triangular profile, one work-group per ray.
// In the centered basis the blocks of Z are [A, B; D, transpose(A)].
// Interchanging the block rows gives a complex symmetric matrix M = J Z.
// Store its lower triangle and use J Z^-1 = J M^-1 J for the sign iteration.

// The widest Bethe projections can exhaust local memory even after
// spilling the previous iterate. Keep the pivot rows local in every layout.
typedef struct {
    __local reduced_complex *data;
    __global reduced_complex *spill;
    __local reduced_complex *rows;
} blaze_matrix;

static inline reduced_complex blaze_get(blaze_matrix m, int i)
{
    return m.spill ? m.spill[i] : m.data[i];
}

static inline void blaze_put(blaze_matrix m, int i, reduced_complex value)
{
    if (m.spill)
        m.spill[i] = value;
    else
        m.data[i] = value;
}

static inline int blaze_index(int i, int j)
{
    int row = max(i, j);
    return row*(row+1)/2 + min(i, j);
}

// Pair a short row of the triangle with a long one.
static inline int2 blaze_entry(int p, int size)
{
    int i = p/(size+1), j = p%(size+1);
    return j <= i ? (int2)(i, j) : (int2)(size-1-i, size-j);
}

// Same four-column symmetric sweep as reduced_negative_inverse, in place.
// Sweeping just the bottom half gives the admittance in the off-diagonal block.
static void blaze_sweep(int size, int stop, blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int packed = size*(size+1)/2;
    __local reduced_complex *rows = matrix.rows;
    __local reduced_complex *columns = rows + 4*size;
    __local reduced_complex *adj = columns + 4*size;
    for (int k = size-4; k >= stop; k -= 4) {
        for (int p = lane; p < 4*size; p += lanes)
            rows[p] = blaze_get(matrix, blaze_index(k+p/size, p%size));
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = lane; p < 16; p += lanes)
            adj[p] = reduced_adjugate(rows+k, size, p/4, p%4);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = lane; p < 4*size; p += lanes) {
            int i = p/4, j = p%4;
            reduced_complex det = cmp0, entry = cmp0;
            for (int l = 0; l < 4; ++l) {
                det += prod_c(rows[k+l], adj[4*l]);
                entry += prod_c(rows[l*size+i], adj[4*l+j]);
            }
            if (i >= k && i < k+4)
                entry = -adj[4*(i-k)+j];
            columns[p] = div_c(entry, det);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = lane; p < packed; p += lanes) {
            int2 ij = blaze_entry(p, size);
            int i = ij.x, j = ij.y, pos = blaze_index(i, j);
            if (j >= k && j < k+4)
                blaze_put(matrix, pos, columns[4*i+j-k]);
            else if (i >= k && i < k+4)
                blaze_put(matrix, pos, columns[4*j+i-k]);
            else {
                reduced_complex entry = blaze_get(matrix, pos);
                for (int l = 0; l < 4; ++l)
                    entry -= prod_c(columns[4*i+l], rows[l*size+j]);
                blaze_put(matrix, pos, entry);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

static inline reduced_real blaze_norm(int size, blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    __local reduced_complex *sums = matrix.rows;
    for (int i = lane; i < size; i += lanes) {
        reduced_real sum = 0;
        for (int j = 0; j < size; ++j)
            sum += abs_c2(blaze_get(matrix, blaze_index(i, j)));
        sums[i] = r2cmp(sum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    reduced_real norm2 = 0;
    for (int i = 0; i < size; ++i)
        norm2 += sums[i].x;
    barrier(CLK_LOCAL_MEM_FENCE);
    return sqrt(norm2);
}

// In the eigenbasis of the projected order matrix, X is diagonal.
// Evaluate epsilon - X^2 in grazing coordinates, including near cutoff.
static inline reduced_complex blaze_diagonal(
        reduced_real normal, reduced_real tangent, reduced_real shift, reduced_complex chi)
{
    return chi + r2cmp(fma(-shift, 2*tangent+shift, normal*normal));
}

static reduced_real blaze_operator(
        int n, reduced_real normal, reduced_real tangent, reduced_real step,
        reduced_complex chi, reduced_complex rotation, reduced_real normC,
        __global const reduced_real *coeff, __global const reduced_real *projectedOrders,
        blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int nn = n*n;
    __local reduced_complex *sums = matrix.rows;
    // D = (epsilon I - X^2) + X (I-C) X. The host supplies I-C as B F.
    for (int i = lane; i < n; i += lanes) {
        reduced_real shift = step*projectedOrders[i];
        reduced_real sum = 0;
        for (int j = 0; j < n; ++j) {
            reduced_real xj = tangent + step*projectedOrders[j];
            reduced_complex d = r2cmp((tangent+shift)*coeff[2*nn+i*n+j]*xj);
            if (i == j)
                d += blaze_diagonal(normal, tangent, shift, chi);
            if (i >= j)
                blaze_put(matrix, blaze_index(i, j), d);
            sum += abs_c2(d);
        }
        sums[i] = r2cmp(sum);
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    reduced_real norm2 = 0;
    for (int i = 0; i < n; ++i)
        norm2 += sums[i].x;
    reduced_real scale = sqrt(sqrt(norm2)/normC);
    for (int p = lane; p < nn; p += lanes) {
        int i = p/n, j = p%n;
        blaze_put(matrix, blaze_index(n+i,j), rotation*(coeff[nn+p]*(tangent+step*projectedOrders[j])));
        if (i >= j) {
            int pos = blaze_index(i,j);
            blaze_put(matrix, pos, prod_c(rotation, blaze_get(matrix, pos))/scale);
            blaze_put(matrix, blaze_index(n+i,n+j), rotation*(scale*coeff[p]));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    return scale;
}

// First Newton inverse. With slope F and R = (epsilon I - X^2)^-1,
// (J Z)^-1 = [scale R, -R X F; -F X R, (I + epsilon F R F)/scale].
// Store the negative inverse of the rotated matrix, just like blaze_sweep.
static void blaze_first_inverse(
        int n, reduced_real normal, reduced_real tangent, reduced_real step,
        reduced_complex chi, reduced_complex rotation, reduced_real scale,
        __global const reduced_real *slope, __global const reduced_real *projectedOrders,
        blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0), packed = n*(2*n+1);
    __local reduced_complex *r = matrix.rows;
    for (int i = lane; i < n; i += lanes) {
        reduced_real shift = step*projectedOrders[i];
        r[i] = rec_c(blaze_diagonal(normal, tangent, shift, chi));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lane; p < packed; p += lanes) {
        int2 ij = blaze_entry(p, 2*n);
        int i = ij.x, j = ij.y;
        reduced_complex value = cmp0;
        if (i < n) {
            if (i == j)
                value = scale*r[i];
        } else if (j < n) {
            value = -slope[(i-n)*n+j]*(tangent+step*projectedOrders[j])*r[j];
        } else {
            i -= n;
            j -= n;
            for (int k = 0; k < n; ++k)
                value += slope[i*n+k]*slope[j*n+k]*r[k];
            value = (prod_c(cmp1+chi, value) + (i == j ? cmp1 : cmp0))/scale;
        }
        blaze_put(matrix, blaze_index(ij.x, ij.y), -prod_c(conj_c(rotation), value));
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

static int blaze_admittance(
        int n, int compact, int sign, reduced_real normal, reduced_real tangent,
        reduced_real step, reduced_complex chi, reduced_complex rotation,
        reduced_real normC, reduced_real traceTolerance, reduced_real signTolerance,
        __global const reduced_real *coeff, __global const reduced_real *projectedOrders,
        __global reduced_complex *result, __global reduced_complex *saved,
        blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int size = 2*n, nn = n*n, packed = size*(size+1)/2;
    __local reduced_complex *sums = matrix.rows;
    __local reduced_complex *previous = compact ? matrix.data : sums + 8*size+16;

    reduced_real scale = blaze_operator(n, normal, tangent, step, chi, rotation,
                                        normC, coeff, projectedOrders, matrix);

    // Slow vacuum modes can need more steps at the tighter FP64 tolerance.
    const int maxSteps = sizeof(reduced_real) == 4 ? 14 : 20;
    for (int iter = 1; iter <= maxSteps; ++iter) {
        for (int p = lane; p < packed; p += lanes) {
            if (compact)
                saved[p] = blaze_get(matrix, p);
            else
                previous[p] = matrix.data[p];
        }
        if (compact)
            barrier(CLK_GLOBAL_MEM_FENCE);
        reduced_real norm = blaze_norm(size, matrix);
        if (iter == 1)
            blaze_first_inverse(n, normal, tangent, step, chi, rotation, scale,
                                coeff+3*nn, projectedOrders, matrix);
        else
            blaze_sweep(size, 0, matrix);
        reduced_real gain = sqrt(blaze_norm(size, matrix)/norm);
        if (!(gain > 0 && isfinite(gain)))
            return 0;
        // Each lane updates both entries related by the J permutation.
        // The sweep has computed the negative inverse.
        for (int p = lane; p < packed; p += lanes) {
            int2 ij = blaze_entry(p, size);
            int u = blaze_index(ij.x, ij.y);
            int v = blaze_index((ij.x+n)%size, (ij.y+n)%size);
            if (u > v)
                continue;
            reduced_complex oldU = compact ? saved[u] : previous[u];
            reduced_complex oldV = compact ? saved[v] : previous[v];
            reduced_complex invU = blaze_get(matrix, u), invV = blaze_get(matrix, v);
            blaze_put(matrix, u, HALF*(gain*oldU - invV/gain));
            blaze_put(matrix, v, HALF*(gain*oldV - invU/gain));
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (iter < 5)
            continue;
        // Xnew^2 - I = (gain X - Xnew)^2. Check the relative correction
        // before counting modes. The trace can cancel long before convergence.
        for (int i = lane; i < size; i += lanes) {
            reduced_real sum = 0;
            for (int j = 0; j < size; ++j) {
                int pos = blaze_index(i, j);
                reduced_complex old = compact ? saved[pos] : previous[pos];
                sum += abs_c2(gain*old - blaze_get(matrix, pos));
            }
            sums[i] = r2cmp(sum);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        reduced_real change = 0;
        for (int i = 0; i < size; ++i)
            change += sums[i].x;
        barrier(CLK_LOCAL_MEM_FENCE);
        reduced_real limit = signTolerance*norm*gain;
        if (change <= limit*limit)
            break;
        if (iter == maxSteps)
            return 0;
    }

    // The two diagonal blocks are transposes. Their combined trace
    // should vanish when the sign selects n modes in each direction.
    if (lane == 0) {
        reduced_complex trace = cmp0;
        for (int i = 0; i < n; ++i)
            trace += blaze_get(matrix, blaze_index(i, n+i));
        sums[0] = trace;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int balanced = 2*abs_c(sums[0]) <= traceTolerance;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!balanced)
        return 0;

    // W/U = scale (Z22 + sign I) Z12^-1.
    for (int i = lane; i < n; i += lanes) {
        int pos = blaze_index(i, n+i);
        blaze_put(matrix, pos, blaze_get(matrix, pos) + cmp1*(reduced_real)sign);
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    blaze_sweep(size, n, matrix);
    for (int p = lane; p < nn; p += lanes)
        result[p] = scale*blaze_get(matrix, blaze_index(p/n, n+p%n));
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    return 1;
}

// Eliminate a single right hand side with partial pivoting. The two
// admittances need not be symmetric even though J Z is symmetric.
static void blaze_solve(int n, __local reduced_complex *mat)
{
    int lane = get_local_id(0), lanes = get_local_size(0), stride = n+1;
    __local reduced_complex *pivot = mat+n*stride;
    for (int k = 0; k < n; ++k) {
        if (lane == 0) {
            int best = k;
            for (int i = k+1; i < n; ++i)
                if (abs_c2(mat[i*stride+k]) > abs_c2(mat[best*stride+k]))
                    best = i;
            pivot[0] = r2cmp((reduced_real)best);
            pivot[1] = mat[best*stride+k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int row = (int)pivot[0].x;
        for (int j = k+lane; j <= n; j += lanes) {
            reduced_complex old = mat[k*stride+j];
            mat[k*stride+j] = div_c(mat[row*stride+j], pivot[1]);
            if (row != k)
                mat[row*stride+j] = old;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = lane; p < n*(n-k); p += lanes) {
            int i = p/(n-k), j = k+1+p%(n-k);
            if (i != k)
                mat[i*stride+j] -= prod_c(mat[i*stride+k], mat[k*stride+j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Both facet integrals have one common phase (restored in solve_blazed).
// Their sinc numerators coincide apart from the parity of the order.
static inline reduced_complex blaze_facets(
        int q, reduced_real t, reduced_real a, reduced_real height)
{
    reduced_real u = t-a*q, v = t+(1-a)*q;
    // Evaluate the sine next to the smaller denominator. Computing it
    // beside the other end loses precision near a facet's specular order.
    reduced_real sine = (fabs(u) <= fabs(v) ? sinpi(u) :
                         ((q&1) ? -sinpi(v) : sinpi(v)))/PI;
    reduced_real back = fabs(u) < (reduced_real)1.e-6 ? 1 : sine/u;
    reduced_real front = fabs(v) < (reduced_real)1.e-6 ? ((q&1) ? -1 : 1) : sine/v;
    return (reduced_complex)(a*back+(1-a)*front, height*(front-back));
}

// Parallel faces in the translated height coordinate. Both polarizations
// share C = coth(i k t Z / 2). Store J C just as for the sign iteration.
static reduced_real blaze_film(
        int n, int compact, reduced_real normal, reduced_real tangent,
        reduced_real step, reduced_complex chi, reduced_real length,
        reduced_real normC, __global const reduced_real *coeff,
        __global const reduced_real *projectedOrders,
        __global reduced_complex *saved, blaze_matrix matrix)
{
    int lane = get_local_id(0), lanes = get_local_size(0);
    int size = 2*n, packed = n*(size+1);
    __local reduced_complex *previous = compact ? matrix.data : matrix.rows + 8*size+16;
    reduced_real scale = blaze_operator(n, normal, tangent, step, chi, cmp1,
                                        normC, coeff, projectedOrders, matrix);
    reduced_real norm = HALF*length*blaze_norm(size, matrix);
    reduced_real limit = sizeof(reduced_real) == 4 ? (reduced_real)0.65 : (reduced_real)0.045;
    int steps = (int)ceil(log2(fmax(ONE, norm/limit)));
    reduced_complex factor = cmpi1*ldexp(HALF*length, -steps);
    for (int p = lane; p < packed; p += lanes)
        blaze_put(matrix, p, prod_c(factor, blaze_get(matrix, p)));
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // The first two sweeps form coth(X) ~ X^-1 + (3 X^-1 + X/5)^-1.
    // Subsequent sweeps double the thickness with (C + C^-1)/2.
    for (int d = -2; d < steps; ++d) {
        if (d != -1) {
            for (int p = lane; p < packed; p += lanes) {
                if (compact)
                    saved[p] = blaze_get(matrix, p);
                else
                    previous[p] = matrix.data[p];
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        }
        blaze_sweep(size, 0, matrix);
        for (int p = lane; p < packed; p += lanes) {
            int2 ij = blaze_entry(p, size);
            int u = blaze_index(ij.x, ij.y);
            int v = blaze_index((ij.x+n)%size, (ij.y+n)%size);
            if (u > v)
                continue;
            reduced_complex oldU = compact ? saved[u] : previous[u];
            reduced_complex oldV = compact ? saved[v] : previous[v];
            reduced_complex invU = -blaze_get(matrix, v), invV = -blaze_get(matrix, u);
            if (d == -2) {
                blaze_put(matrix, u, 3*invU + oldU/5);
                blaze_put(matrix, v, 3*invV + oldV/5);
                if (compact) {
                    saved[u] = invU;
                    saved[v] = invV;
                } else {
                    previous[u] = invU;
                    previous[v] = invV;
                }
            } else {
                reduced_real gain = d == -1 ? ONE : HALF;
                blaze_put(matrix, u, gain*(oldU+invU));
                blaze_put(matrix, v, gain*(oldV+invV));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
    return scale;
}

// When the augmented film system does not fit locally, keep the active
// pivot row in local memory and store the other rows in device scratch.
static void blaze_solve_compact(
        int n, __global reduced_complex *mat, __local reduced_complex *pivot)
{
    int lane = get_local_id(0), lanes = get_local_size(0), stride = n+1;
    for (int k = 0; k < n; ++k) {
        if (lane == 0) {
            int best = k;
            for (int i = k+1; i < n; ++i)
                if (abs_c2(mat[i*stride+k]) > abs_c2(mat[best*stride+k]))
                    best = i;
            pivot[0] = r2cmp((reduced_real)best);
            pivot[1] = mat[best*stride+k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int row = (int)pivot[0].x;
        for (int j = k+lane; j <= n; j += lanes) {
            reduced_complex value = div_c(mat[row*stride+j], pivot[1]);
            if (row != k)
                mat[row*stride+j] = mat[k*stride+j];
            mat[k*stride+j] = value;
            pivot[j+2] = value;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        for (int p = lane; p < n*(n-k); p += lanes) {
            int i = p/(n-k), j = k+1+p%(n-k);
            if (i != k)
                mat[i*stride+j] -= prod_c(mat[i*stride+k], pivot[j+2]);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

static void blaze_film_match(
        int n, int compact, reduced_complex upper, reduced_complex lower,
        __global const reduced_complex *top, __global const reduced_complex *sub,
        blaze_matrix film, __local const reduced_complex *rhs,
        __global reduced_complex *saved, __local reduced_complex *mat,
        __local reduced_complex *field, __local reduced_complex *derivative)
{
    int lane = get_local_id(0), lanes = get_local_size(0), size = 2*n;
    // Match (C-I) field_top = (C+I) field_bottom. Substitute the two
    // half-space admittances to solve for the fields on both interfaces.
    for (int p = lane; p < size*(size+1); p += lanes) {
        int i = p/(size+1), col = p%(size+1), j = col%n;
        int row = (i+n)%size;  // undo J
        reduced_complex value = cmp0;
        if (col < n || col == size) {
            for (int k = 0; k < n; ++k) {
                reduced_complex c = blaze_get(film, blaze_index(row, k+n)) - (i == k+n ? cmp1 : cmp0);
                value += prod_c(c, col == size ? rhs[k] : top[k*n+j]);
            }
            value = prod_c(upper, value);
            if (col < n)
                value += blaze_get(film, blaze_index(row, j)) - (i == j ? cmp1 : cmp0);
        } else {
            for (int k = 0; k < n; ++k) {
                reduced_complex c = blaze_get(film, blaze_index(row, k+n)) + (i == k+n ? cmp1 : cmp0);
                value += prod_c(c, sub[k*n+j]);
            }
            value = -prod_c(lower, value) - blaze_get(film, blaze_index(row, j)) - (i == j ? cmp1 : cmp0);
        }
        if (compact)
            saved[p] = value;
        else
            mat[p] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (compact)
        blaze_solve_compact(size, saved, mat);
    else
        blaze_solve(size, mat);
    for (int i = lane; i < n; i += lanes) {
        int p = i*(size+1)+size;
        field[i] = compact ? saved[p] : mat[p];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < n; i += lanes) {
        reduced_complex value = -rhs[i];
        for (int j = 0; j < n; ++j)
            value += prod_c(top[i*n+j], field[j]);
        derivative[i] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void blaze_amplitudes(
        int n, int modes, int orders, int firstPol, int pols, int compact,
        reduced_real a, reduced_real height, reduced_real normC,
        reduced_real rotationX, reduced_real rotationY, reduced_real traceTolerance,
        reduced_real signTolerance,
        __global const reduced_real *rays, __global const reduced_complex *contrast,
        __global const int *selected, __global const reduced_real *coeff,
        __global const reduced_real *projectedOrders,
        __global const reduced_real *basis, __global reduced_complex *output,
        __global int *status,
        __global reduced_complex *scratch, __local reduced_complex *work, int coated)
{
    int ray = get_group_id(0), lane = get_local_id(0), lanes = get_local_size(0);
    rays += (coated ? 4 : 3)*ray;
    reduced_real normal = rays[0], tangent = rays[1], step = rays[2];
    int direction = step < 0 ? -1 : 1;
    reduced_complex chi = contrast[coated ? 2*ray : ray];
    reduced_complex film = coated ? contrast[2*ray+1] : cmp0;
    reduced_complex rotation = (reduced_complex)(rotationX, rotationY);
    // Layouts 0, 1, 2 spill neither, the previous, or both sign iterates.
    // Reuse the previous iterate for the augmented boundary system.
    int packed = n*(2*n+1);
    int savedSize = compact ? (coated ? 2*packed : packed) : 0;
    int spill = compact == 2;
    __global reduced_complex *top = scratch + (size_t)ray*(2*n*n+savedSize+spill*packed);
    __global reduced_complex *sub = top+n*n;
    __global reduced_complex *saved = sub+n*n;
    blaze_matrix matrix = {work, spill ? saved+savedSize : 0, spill ? work : work+packed};
    if (!blaze_admittance(n, compact, 1, normal, tangent, step, cmp0, rotation,
                          normC, traceTolerance, signTolerance, coeff, projectedOrders,
                          top, saved, matrix) ||
        !blaze_admittance(n, compact, -1, normal, tangent, step, chi, rotation,
                          normC, traceTolerance, signTolerance, coeff, projectedOrders,
                          sub, saved, matrix)) {
        if (lane == 0)
            status[ray] = 1;
        return;
    }

    reduced_real scale = ONE;
    if (coated)
        scale = blaze_film(n, compact, normal, tangent, step, film, rays[3],
                           normC, coeff, projectedOrders, saved, matrix);
    __local reduced_complex *mat = coated ? matrix.rows : work;
    int match = coated ? (compact ? 2*n+3 : 2*packed+2) : (spill ? n+3 : n*(n+1)+2);
    __local reduced_complex *inc = mat + match;
    __local reduced_complex *rhs = inc+n;
    __local reduced_complex *u = rhs+n;
    __local reduced_complex *w = u+modes;
    __local reduced_complex *terms = w+modes;
    reduced_real h = height/fabs(step);
    for (int j = lane; j < modes; j += lanes)
        terms[j] = blaze_facets(direction*(j-modes/2), h*normal, a, height);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < n; i += lanes) {
        reduced_complex integral = cmp0;
        for (int j = 0; j < modes; ++j)
            integral += basis[j*n+i]*terms[j];
        inc[i] = integral;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < n; i += lanes) {
        reduced_complex value = r2cmp(normal*inc[i].x+tangent*inc[i].y);
        for (int j = 0; j < n; ++j)
            value += top[i*n+j]*inc[j].x;
        rhs[i] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int pol = 0; pol < pols; ++pol) {
        if (coated) {
            reduced_complex upper = (firstPol+pol ? cmp1+film : cmp1)/scale;
            reduced_complex lower = firstPol+pol ? div_c(upper, cmp1+chi) : upper;
            blaze_film_match(n, compact, upper, lower, top, sub, matrix, rhs,
                             saved, mat, terms, inc);
        } else {
            reduced_complex factor = firstPol+pol ? rec_c(cmp1+chi) : cmp1;
            for (int p = lane; p < n*(n+1); p += lanes) {
                int i = p/(n+1), j = p%(n+1);
                reduced_complex value = j == n ? rhs[i] : top[i*n+j] - prod_c(factor, sub[i*n+j]);
                if (spill)
                    saved[p] = value;
                else
                    mat[p] = value;
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            if (spill)
                blaze_solve_compact(n, saved, mat);
            else
                blaze_solve(n, mat);
            for (int i = lane; i < n; i += lanes) {
                int p = i*(n+1)+n;
                terms[i] = spill ? saved[p] : mat[p];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int i = lane; i < n; i += lanes) {
                reduced_complex derivative = cmp0;
                for (int j = 0; j < n; ++j)
                    derivative += prod_c(sub[i*n+j], terms[j]);
                inc[i] = prod_c(factor, derivative);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int j = lane; j < modes; j += lanes) {
            reduced_complex field = cmp0, derivative = cmp0;
            for (int i = 0; i < n; ++i) {
                reduced_real weight = basis[j*n+i];
                field += weight*terms[i];
                derivative += weight*inc[i];
            }
            u[j] = field;
            w[j] = derivative;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < orders; ++j) {
            int order = selected[ray*orders+j];
            reduced_real shift = -order*step;
            reduced_real beta = sqrt(normal*normal - shift*(2*tangent+shift));
            for (int l = lane; l < modes; l += lanes) {
                int q = -direction*(order+l-modes/2);
                reduced_complex fs = blaze_facets(q, h*beta, a, height);
                terms[l] = fs.x*w[l] + (beta*fs.x-(tangent+shift)*fs.y)*u[l];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane == 0) {
                reduced_complex sum = cmp0;
                for (int l = 0; l < modes; ++l)
                    sum += terms[l];
                output[(ray*pols+pol)*orders+j] = sum/(2*beta);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

__kernel void get_amplitude_grating_blazed_reduced(
        int n, int modes, int orders, int firstPol, int pols, int compact,
        reduced_real a, reduced_real height, reduced_real normC,
        reduced_real rotationX, reduced_real rotationY, reduced_real traceTolerance,
        reduced_real signTolerance,
        __global const reduced_real *rays, __global const reduced_complex *contrast,
        __global const int *selected, __global const reduced_real *coeff,
        __global const reduced_real *projectedOrders,
        __global const reduced_real *basis, __global reduced_complex *output,
        __global int *status,
        __global reduced_complex *scratch, __local reduced_complex *work)
{
    blaze_amplitudes(n, modes, orders, firstPol, pols, compact, a, height, normC,
                     rotationX, rotationY, traceTolerance, signTolerance, rays, contrast,
                     selected, coeff, projectedOrders, basis, output, status, scratch, work, 0);
}

__kernel void get_amplitude_grating_blazed_coated(
        int n, int modes, int orders, int firstPol, int pols, int compact,
        reduced_real a, reduced_real height, reduced_real normC,
        reduced_real rotationX, reduced_real rotationY, reduced_real traceTolerance,
        reduced_real signTolerance,
        __global const reduced_real *rays, __global const reduced_complex *contrast,
        __global const int *selected, __global const reduced_real *coeff,
        __global const reduced_real *projectedOrders,
        __global const reduced_real *basis, __global reduced_complex *output,
        __global int *status,
        __global reduced_complex *scratch, __local reduced_complex *work)
{
    blaze_amplitudes(n, modes, orders, firstPol, pols, compact, a, height, normC,
                     rotationX, rotationY, traceTolerance, signTolerance, rays, contrast,
                     selected, coeff, projectedOrders, basis, output, status, scratch, work, 1);
}
