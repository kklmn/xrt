// Linear-strain Takagi-Taupin solver. See materials/pytte_reduced.py.
// One work-item per ray. Both polarizations use the same incident geometry.
// tt_real and tt_complex follow the precision selected in materials.cl.

typedef struct {
    tt_complex u, v;
} tt_fields;

typedef struct {
    int split;
    tt_real first, last;  // Re(d^2)/(4g) modulo 2*pi at the two boundaries
} tt_phases;

typedef struct {
    tt_complex w, plus;
    tt_complex r, s;  // diffracted / forward for the two local modes
    tt_complex a, b;  // corrections to their integrated phases
} tt_modes;

static inline tt_complex tt_i(tt_complex x)
{
    return (tt_complex)(-x.y, x.x);
}

static inline tt_complex tt_log(tt_complex x)
{
    return (tt_complex)(log(abs_c(x)), atan2(x.y, x.x));
}

static inline tt_complex tt_poly(__constant const tt_real *c, int n,
                                 tt_complex x)
{
    tt_complex p = r2cmp(c[n-1]);
    for (int j = n-2; j >= 0; --j)
        p = prod_c(x, p) + r2cmp(c[j]);
    return p;
}

// _coefficients() packs six mode polynomials of lengths 1..6, followed
// by five integrated phase polynomials of lengths 3,5,7,9,11 per branch.
static inline tt_complex tt_mode(__constant const tt_real *coeff,
                                 tt_complex m, tt_complex z)
{
    tt_complex p = cmp0;
    for (int n = 6; n > 0; --n)
        p = tt_poly(coeff + n*(n-1)/2, n, m) + prod_c(z, p);
    return cmp1 + prod_c(z, p);
}

static inline tt_complex tt_phase(__constant const tt_real *coeff,
                                  tt_complex shift, tt_complex t)
{
    tt_complex p = cmp0;
    for (int n = 5; n > 0; --n)
        p = tt_poly(coeff + n*n-1, 2*n+1, shift) + prod_c(t, p);
    return -prod_c(t, p);
}

static inline tt_modes tt_endpoint(tt_complex d, tt_real g, tt_complex B,
                                   tt_complex C, tt_real sheet,
                                   __constant const tt_real *coeff)
{
    tt_modes out;
    tt_complex w2 = sqr_c(d) + C;
    out.w = sheet * sqrt_c(w2);
    tt_complex m = div_c(d, out.w);
    tt_complex z = div_c((tt_complex)(0, g), w2);
    tt_complex large = m.x >= 0 ? d + out.w : d - out.w;
    tt_complex small = div_c(-C, large);
    out.plus = m.x >= 0 ? large : small;
    tt_complex minus = m.x >= 0 ? small : large;

    // Evaluate (m-1) and i*g*(m-1)/C without cancellation.
    tt_complex inv = rec_c(prod_c(out.w, out.plus));
    tt_complex shift = -prod_c(C, inv);
    tt_complex t = -g*tt_i(inv);
    out.r = -HALF*prod_c(div_c(out.plus, B), tt_mode(coeff, m, z));
    out.s = -HALF*prod_c(div_c(minus, B), tt_mode(coeff, -m, z));
    out.a = tt_phase(coeff + 21, shift, t);
    out.b = tt_phase(coeff + 21 + 35, shift, t);
    return out;
}

// Evaluate d*w/(4g) using the pre-reduced phase of d^2. Choose s so
// d + s*w is the larger factor, then d*w = s*(d^2 + d*C/(d + s*w)).
static inline tt_complex tt_split_phase(tt_complex d, tt_complex w,
                                       tt_complex C, tt_real g, tt_real base)
{
    tt_real s = dot(d, w) < 0 ? -ONE : ONE;
    tt_complex square = (tt_complex)(base, d.x*d.y/(2*g));
    return s*(square + prod_c(C, div_c(d, d+s*w))/(4*g));
}

static inline tt_fields tt_mix(tt_fields y, tt_modes in, tt_modes out,
                               tt_complex ea, tt_complex eb, int laue)
{
    tt_complex f = prod_c(prod_c(in.s, y.u) - y.v, ea);
    tt_complex h = prod_c(y.v - prod_c(in.r, y.u), eb);
    y.u = f + h;
    y.v = prod_c(out.r, f) + prod_c(out.s, h);
    if (laue) {
        y.u = div_c(y.u, in.s - in.r);
        y.v = div_c(y.v, in.s - in.r);
    } else {
        y.v = div_c(y.v, y.u);
        y.u = cmp1;
    }
    return y;
}

static inline tt_fields tt_wing(tt_fields y, tt_fields *second,
                                tt_complex d1, tt_complex d2,
                                tt_real g, tt_complex B, tt_complex H,
                                int laue, tt_phases ph,
                                __constant const tt_real *coeff)
{
    tt_real sheet = (d1.x < 0 && d2.x < 0) ? -ONE : ONE;
    tt_complex C = -4*prod_c(B, H);
    tt_modes in = tt_endpoint(d1, g, B, C, sheet, coeff);
    tt_modes out = tt_endpoint(d2, g, B, C, sheet, coeff);
    tt_complex lp = tt_log(div_c(out.plus, in.plus));
    tt_complex integral;
    if (ph.split) {
        integral = tt_split_phase(d2, out.w, C, g, ph.last)
                 - tt_split_phase(d1, in.w, C, g, ph.first) + prod_c(C, lp)/(4*g);
    } else {
        integral = (prod_c(d2, out.w) - prod_c(d1, in.w) + prod_c(C, lp))/(4*g);
    }
    tt_complex phase = tt_i(integral) - HALF*lp;
    tt_complex a = phase + (out.a - in.a);
    tt_complex b = -phase + (out.b - in.b);
    tt_complex common = laue ? -HALF*tt_log(div_c(out.w, in.w))
                             : r2cmp(-fmax(a.x, b.x));
    tt_complex ea = exp_c(common + a), eb = exp_c(common + b);
    if (second)
        *second = tt_mix(*second, in, out, ea, eb, laue);
    return tt_mix(y, in, out, ea, eb, laue);
}

// f_0 = cosh(sqrt(q)), f_1 = sinh(sqrt(q))/sqrt(q), f_(j+1) = f_j'/j.
// The common Bragg scale cancels out of the amplitude ratio.
static inline void tt_functions(tt_complex q, int laue, tt_complex f[11])
{
    tt_complex root = sqrt_c(q);
    tt_real scale = laue ? 0 : fmax((tt_real)0, root.x-4);
    tt_complex ep = exp_c(root - r2cmp(scale));
    tt_complex em = exp_c(-root - r2cmp(scale));
    tt_complex c = HALF*(ep+em);
    tt_complex s = abs_c2(q) < (tt_real)1e-6
        ? cmp1 + q/6 + sqr_c(q)/120 : HALF*div_c(ep-em, root);
    f[0] = c;
    if (abs_c(q) >= 121) {
        f[1] = s;
        f[2] = HALF*div_c(c-s, q);
        for (int j = 2; j < 10; ++j) {
            tt_real a = (4*j-2)*(j-1), b = 4*j*(j-1);
            f[j+1] = div_c(f[j-1] - a*f[j], q)/b;
        }
        return;
    }

    // Miller recurrence on (2j-1)! f_j. Normalize with both c and s.
    tt_complex a = cmp1, b = cmp0;
    for (int j = 35; j > 0; --j) {
        if (j <= 10)
            f[j] = a;
        tt_complex prev = a + prod_c(q, b)/(tt_real)(4*j*j-1);
        b = a;
        a = prev;
    }
    tt_complex factor = (prod_c(conj_c(a), c) + prod_c(conj_c(b), s))
                      / (abs_c2(a) + abs_c2(b));
    for (int j = 1; j <= 10; ++j) {
        f[j] = prod_c(f[j], factor);
        factor /= (tt_real)((2*j)*(2*j+1));
    }
}

typedef struct {
    tt_complex plus, minus, x, w;
    tt_complex dx, dw;  // (x-t)/(i*k)^2 and w/(i*k) in the flat limit
} tt_step;

// Expansion of the midpoint transfer matrix through order g^6.
static inline tt_step tt_interval(tt_complex d, tt_real g, tt_complex B,
                                  tt_complex H, tt_real h, int laue)
{
    tt_complex a = -HALF*h*tt_i(d);
    tt_complex b = prod_c(B, H)*(h*h);
    tt_real k = -HALF*g*h*h, k2 = -k*k;  // gradient coefficient is i*k
    tt_complex f[11];
    tt_functions(b + sqr_c(a), laue, f);

    tt_complex b2 = sqr_c(b);
    tt_complex c = f[0] + k2*prod_c(b, f[3]/3 + k2*(
        (25*prod_c(b, f[6]) + 18*f[5])*2/15 + k2*8*(
        980*prod_c(b2, f[9]) + 1323*prod_c(b, f[8]) + 405*f[7])/63));
    tt_complex t = f[1] + k2*prod_c(b, 2*f[4] + k2*(
        8*(5*prod_c(b, f[7]) + 3*f[6]) + k2*16*(
        140*prod_c(b2, f[10]) + 168*prod_c(b, f[9]) + 45*f[8])));
    tt_complex dx = 2*f[3] + k2*(
        8*(5*prod_c(b, f[6]) + 3*f[5]) + k2*16*(
        140*prod_c(b2, f[9]) + 168*prod_c(b, f[8]) + 45*f[7]));
    tt_complex dw = f[2] + k2*(2*(4*prod_c(b, f[5]) + 3*f[4])
        + k2*8*(35*prod_c(b2, f[8]) + 48*prod_c(b, f[7]) + 15*f[6]));
    tt_complex at = prod_c(a, t);
    tt_step step = {c+at, c-at, t+k2*dx, k*tt_i(dw), dx, dw};
    return step;
}

static inline tt_fields tt_apply(tt_fields y, tt_step step, tt_complex B,
                                 tt_complex H, tt_real h, int laue)
{
    tt_complex u = prod_c(step.plus, y.u)
                 - h*tt_i(prod_c(B, prod_c(step.x+step.w, y.v)));
    tt_complex v = prod_c(step.minus, y.v)
                 + h*tt_i(prod_c(H, prod_c(step.x-step.w, y.u)));
    y.u = laue ? u : cmp1;
    y.v = laue ? v : div_c(v, u);
    return y;
}

static inline tt_complex tt_propagate(
        tt_complex d0, tt_real g, tt_complex B, tt_complex H,
        tt_real thickness, int laue, int transmitted, tt_phases ph,
        __constant const tt_real *coeff, tt_complex *dq)
{
    tt_real span = laue ? -thickness : thickness;
    tt_real sweep = g*span;
    tt_complex d1 = laue ? d0 : d0 - r2cmp(sweep);
    tt_complex d2 = laue ? d0 + r2cmp(sweep) : d0;
    tt_real root = sqrt(fabs(g));
    tt_real start = 0, stop = 1, edge = 0;
    if (thickness*root > sqrt(TWO) && abs_c2(B) > 0 && abs_c2(H) > 0) {
        tt_complex bh = prod_c(B, H);
        edge = laue ? sqrt(fmax((tt_real)0, 64*fabs(g) + 4*bh.x))
                    : 2*sqrt(abs_c(bh)) + 8*root;
        tt_real left = clamp((-edge - d1.x)/sweep, (tt_real)0, ONE);
        tt_real right = clamp((edge - d1.x)/sweep, (tt_real)0, ONE);
        start = edge == 0 ? ONE : fmin(left, right);
        stop = edge == 0 ? ONE : fmax(left, right);
    }

    tt_fields y = {cmp1, cmp0}, other = {cmp0, cmp1};
    tt_fields *second = dq ? &other : 0;
    // Use the known detunings at internal boundaries. Reconstructing them
    // from fractions of a long sweep loses precision near the far surface.
    tt_complex dl = start == 1 ? d2 : d1;
    tt_complex dr = stop == 0 ? d1 : d2;
    if (start > 0 && start < 1)
        dl.x = copysign(edge, -sweep);
    if (stop > 0 && stop < 1)
        dr.x = copysign(edge, sweep);
    if (start > 0) {
        tt_phases first = ph;
        if (ph.split && start < 1)
            first.last = (edge*edge - d1.y*d1.y)/(4*g);
        y = tt_wing(y, second, d1, dl, g, B, H, laue, first, coeff);
    }
    if (stop > start) {
        tt_real width = start == 0 && stop == 1 ? span : (dr.x-dl.x)/g;
        int n = max(1, (int)ceil(fabs(width)*root/sqrt(TWO)));
        tt_real h = width/n;
        for (int i = 0; i < n; ++i) {
            tt_complex mid = dl + r2cmp(g*h*(i+HALF));
            tt_step step = tt_interval(mid, g, B, H, h, laue);
            y = tt_apply(y, step, B, H, h, laue);
            if (dq) {
                if (n == 1 && start == 0 && stop == 1) {
                    // Factor g out of the endpoint difference analytically.
                    // This also handles exactly constant detuning.
                    if (transmitted)
                        *dq = -h*h*tt_i(prod_c(prod_c(B, H), step.dw));
                    else {
                        tt_complex w = step.dw + HALF*g*h*h*tt_i(step.dx);
                        *dq = HALF*tt_i(h*h*prod_c(prod_c(H, mid), w) - y.v);
                    }
                    return transmitted ? y.u : y.v;
                }
                other = tt_apply(other, step, B, H, h, laue);
            }
        }
    }
    if (stop < 1) {
        tt_phases last = ph;
        if (ph.split && stop > 0)
            last.first = (edge*edge - d1.y*d1.y)/(4*g);
        y = tt_wing(y, second, dr, d2, g, B, H, laue, last, coeff);
    }
    if (dq) {
        // sweep = -g*t. Restore the common phase on the host, as for y.
        *dq = transmitted ? tt_i(prod_c(B, y.v) + prod_c(H, other.u))/sweep
                          : -tt_i(prod_c(d2, y.v) + prod_c(H, y.u-other.v))/sweep;
    }
    return transmitted ? y.u : y.v;
}

__kernel void get_amplitudes_pytte_reduced(
        tt_real thickness, int laue, int transmitted,
        __global const tt_complex *detuning, __global const tt_real *gradient,
        __global const tt_complex *cb, __global const tt_complex *ch_in,
        __global const tt_real *polarization, __constant const tt_real *coeff,
        __global tt_complex *amp_s, __global tt_complex *amp_p)
{
    int i = get_global_id(0);
    tt_real g = gradient[i], p = polarization[i];
    tt_complex d = detuning[i], B = cb[i], H = ch_in[i];
    tt_phases ph = {0, 0, 0};
    amp_s[i] = tt_propagate(d, g, B, H, thickness, laue, transmitted, ph, coeff, 0);
    amp_p[i] = tt_propagate(d, g, B*p, H*p, thickness, laue, transmitted, ph, coeff, 0);
}

// FP32 Laue only. Pass one additional pair of surface phases per ray.
__kernel void get_amplitudes_pytte_reduced_laue(
        tt_real thickness, int laue, int transmitted,
        __global const tt_complex *detuning, __global const tt_real *gradient,
        __global const tt_complex *cb, __global const tt_complex *ch_in,
        __global const tt_real *polarization, __global const tt_complex *phases,
        __constant const tt_real *coeff,
        __global tt_complex *amp_s, __global tt_complex *amp_p)
{
    int i = get_global_id(0);
    tt_real g = gradient[i], p = polarization[i];
    tt_complex d = detuning[i], B = cb[i], H = ch_in[i];
    tt_phases ph = {1, phases[i].x, phases[i].y};
    amp_s[i] = tt_propagate(d, g, B, H, thickness, laue, transmitted, ph, coeff, 0);
    amp_p[i] = tt_propagate(d, g, B*p, H*p, thickness, laue, transmitted, ph, coeff, 0);
}

// Separate entry points let amplitude-only kernels discard the second column.
__kernel void get_amplitudes_pytte_reduced_derivative(
        tt_real thickness, int laue, int transmitted,
        __global const tt_complex *detuning, __global const tt_real *gradient,
        __global const tt_complex *cb, __global const tt_complex *ch_in,
        __global const tt_real *polarization, __constant const tt_real *coeff,
        __global tt_complex *amp_s, __global tt_complex *amp_p,
        __global tt_complex *ds, __global tt_complex *dp)
{
    int i = get_global_id(0);
    tt_real g = gradient[i], p = polarization[i];
    tt_complex d = detuning[i], B = cb[i], H = ch_in[i], dq;
    tt_phases ph = {0, 0, 0};
    amp_s[i] = tt_propagate(d, g, B, H, thickness, laue, transmitted, ph, coeff, &dq);
    ds[i] = dq;
    amp_p[i] = tt_propagate(d, g, B*p, H*p, thickness, laue, transmitted, ph, coeff, &dq);
    dp[i] = dq;
}

__kernel void get_amplitudes_pytte_reduced_laue_derivative(
        tt_real thickness, int laue, int transmitted,
        __global const tt_complex *detuning, __global const tt_real *gradient,
        __global const tt_complex *cb, __global const tt_complex *ch_in,
        __global const tt_real *polarization, __global const tt_complex *phases,
        __constant const tt_real *coeff,
        __global tt_complex *amp_s, __global tt_complex *amp_p,
        __global tt_complex *ds, __global tt_complex *dp)
{
    int i = get_global_id(0);
    tt_real g = gradient[i], p = polarization[i];
    tt_complex d = detuning[i], B = cb[i], H = ch_in[i], dq;
    tt_phases ph = {1, phases[i].x, phases[i].y};
    amp_s[i] = tt_propagate(d, g, B, H, thickness, laue, transmitted, ph, coeff, &dq);
    ds[i] = dq;
    amp_p[i] = tt_propagate(d, g, B*p, H*p, thickness, laue, transmitted, ph, coeff, &dq);
    dp[i] = dq;
}
