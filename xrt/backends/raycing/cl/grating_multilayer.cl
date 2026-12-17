// Laminar multilayer gratings, with symmetric harmonics -N through +N.
// ray = (incident normal, tangent, lambda/period, k, reference admittance).
// Coefficients of tan(sqrt(z)/2)/(sqrt(z)/2). The longer expansion lets
// us start with a thicker slice and avoid amplifying FP32 roundoff.
__constant reduced_real mg_tangent[] = {
    1, (reduced_real)1/12, (reduced_real)1/120, (reduced_real)0.0008432539682539682,
    (reduced_real)0.00008542768959435626, (reduced_real)0.000008655503447170113,
    (reduced_real)8.769843839288283e-7, (reduced_real)8.885707928780018e-8
};

static inline reduced_real mg_beta2(__global const reduced_real *ray, reduced_real m)
{
    reduced_real shift = m*ray[2];
    return ray[0]*ray[0] - shift*(2*ray[1]+shift);
}

// Compile the same algorithm for both address spaces (OpenCL 1.2).
// run_parallel selects the second layout if the local workspace won't fit.
#define MG(name) mg_local_##name
#define MG_MEM __local
#define MG_FENCE CLK_LOCAL_MEM_FENCE
#include "grating_multilayer_impl.cl"
#undef MG
#undef MG_MEM
#undef MG_FENCE
#define MG(name) mg_global_##name
#define MG_MEM __global
#define MG_FENCE CLK_GLOBAL_MEM_FENCE
#include "grating_multilayer_impl.cl"
#undef MG
#undef MG_MEM
#undef MG_FENCE

__kernel void get_amplitude_zone_plate(
        int n, reduced_real height, int orders, int firstPol, int pols,
        reduced_real sliceLimit, int membrane, int reflect, int center, int useGlobal,
        __global const reduced_real *rays,
        __global const reduced_complex *chi, __global const int *selected,
        __global const reduced_complex *support,
        __global const reduced_real *mask, __global const reduced_real *spectrum,
        __global const reduced_real *modes,
        __global reduced_complex *output, __global reduced_complex *scratch,
        __local reduced_complex *work)
{
    size_t ray = get_group_id(0);
    selected += ray*orders;
    output += ray*pols*orders;
    support = membrane ? support + ray*pols*2*n : 0;
    if (useGlobal)
        mg_global_binary(n, height, orders, firstPol, pols, reflect, sliceLimit, rays+9*ray,
                         chi[ray], selected, support, mask, spectrum, modes, center, output,
                         scratch + ray*(6*n*n+3*n));
    else
        mg_local_binary(n, height, orders, firstPol, pols, reflect, sliceLimit, rays+9*ray,
                        chi[ray], selected, support, mask, spectrum, modes, center, output, work);
}

__kernel void get_amplitude_grating_multilayer(
        int n, int layers, int materials, int orders, int firstPol, int pols,
        reduced_real sliceLimit, int finiteBase, int transmit, int useGlobal,
        __global const reduced_real *rays,
        __global const reduced_complex *chi, __global const int *selected,
        __global const reduced_complex *support,
        __global const reduced_real *widths, __global const int *plan,
        __global const reduced_real *mask, __global const reduced_real *spectrum,
        __global reduced_complex *output, __global reduced_complex *scratch,
        __local reduced_complex *work)
{
    size_t ray = get_group_id(0);
    chi += ray*materials;
    selected += ray*orders;
    output += ray*pols*orders;
    support = finiteBase ? support + ray*pols*2*n : 0;
    if (useGlobal)
        mg_global_solve(n, layers, orders, firstPol, pols, sliceLimit, rays+5*ray, chi,
                        selected, widths, plan, mask, spectrum, support, transmit, output,
                        scratch + ray*((10+transmit)*n*n+3*n));
    else
        mg_local_solve(n, layers, orders, firstPol, pols, sliceLimit, rays+5*ray, chi,
                       selected, widths, plan, mask, spectrum, support, transmit, output, work);
}
