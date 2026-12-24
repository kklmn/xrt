//__author__ = "Konstantin Klementiev, Roman Chernikov"
//__date__ = "19 Dec 2021"

#define PRIVATELAYERS 1000
#ifdef cl_khr_fp64
#if __OPENCL_VERSION__<120
#pragma OPENCL EXTENSION cl_khr_fp64: enable
#endif
#endif

#include "xrt_complex_float.cl"

__constant float PI = 3.141592653589793238;
__constant float twoPI = 6.283185307179586476;
__constant float halfPI = 1.570796326794896619;
__constant float revPI = 0.31830988618379067;
__constant float ch = 12398.4186;  // {5}   {c*h[eV*A]}
__constant float chbar = 1973.269606712496640;  // {c*hbar[eV*A]}
__constant float r0 = 2.817940285e-5;  // A
__constant float avogadro = 6.02214199e23;  // atoms/mol
//__constant float HALF = 0.5;
__constant float TWO = (float)2.;
__constant float ONE = (float)1.;

//__constant float QUAR = 0.25;
//__constant float HALF = 0.5;
//__constant float TWO = 2.;
//__constant float SIX = 6.;
__constant float REVSIX = 1./6.;
__constant float REV24 = 1./24.;
__constant float REV720 = 1./720.;
__constant float REV1440 = 1./1440.;

__constant float cx_dp[6] = {1./5., 3./10., 4./5., 8./9., 1., 1.};
__constant float c_out_dp[7] = {35./384., 0, 500./1113., 125./192., -2187./6784., 11./84., 0};
__constant float c_out_dp4[7] = {5179./57600., 0.0, 7571./16695., 393./640., -92097./339200., 187./2100., 1./40.};
__constant float cy_dp[6][6] = {
        {1./5., 0, 0, 0, 0, 0},
        {3./40.,	9./40., 0, 0, 0, 0},
        {44./45., -56./15., 32./9., 0, 0, 0},
        {19372./6561., -25360./2187., 64448./6561.,-212./729., 0, 0},
        {9017./3168., -355./33., 46732./5247., 49./176.,-5103./18656., 0},
        {35./384., 0, 500./1113., 125./192.,-2187./6784., 11./84.}};


float get_f0(float qOver4pi, int iN, __global float* f0cfs) {
    float res = f0cfs[iN*11+5];
    for (int i=0;i<5;i++)
    {
            res += f0cfs[iN*11+i] * exp(-f0cfs[iN*11+i+6] * qOver4pi * qOver4pi);
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return res;
  }


float2 get_f1f2(float E, int iN, int VectorMax,
                 __global float* E_vector,
                 __global float* f1_vector, __global float* f2_vector) {
    int pn = floor((VectorMax-1)*log(E-E_vector[iN*300])/log(E_vector[iN*300+VectorMax]-E_vector[iN*300]));
    if (E_vector[iN*300+pn]>E)
      {
        while (E_vector[iN*300+pn] > E) pn--;
      }
    else
      {
        while (E_vector[iN*300+pn] < E) pn++;
        pn--;
      }
    mem_fence(CLK_LOCAL_MEM_FENCE);

    float dE = (E - E_vector[iN*300+pn]) / (E_vector[iN*300+pn+1]-E_vector[iN*300+pn]);

    float f1 = f1_vector[iN*300+pn] + dE *(f1_vector[iN*300+pn+1] - f1_vector[iN*300+pn]);
    float f2 = f2_vector[iN*300+pn] + dE *(f2_vector[iN*300+pn+1] - f2_vector[iN*300+pn]);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return (float2)(f1, f2);
  }

float8 get_structure_factor_fcc(float E, float factDW,
                                  int4 hkl_i, float sinThetaOverLambda,
                                  const int maxEl,  __global float* elements,
                                  __global float* f0cfs, __global float* E_vector,
                                  __global float* f1_vector, __global float* f2_vector)  {
        float4 hkl;
        hkl.x = (float)hkl_i.x;
        hkl.y = (float)hkl_i.y;
        hkl.z = (float)hkl_i.z;
        hkl.w = 0;
        float2 anomalousPart = get_f1f2(E, 0, round(elements[7]), E_vector, f1_vector, f2_vector);
        float2 F0 = 4 * ((float2)(elements[5],0) + anomalousPart) * factDW;
        float residue = dot(fabs(remainder(hkl,TWO)), ONE);
        float Fcoef=0.;

        if (residue==0 || residue==3) Fcoef = ONE;
        float2 Fhkl = 4 * Fcoef * factDW *
                         (r2cmp(get_f0(sinThetaOverLambda, 0, f0cfs)) + anomalousPart);
        return (float8)(F0, Fhkl, Fhkl, cmp0);
  }

float Si_dl_l(float t)  {
        float res;
        float t2 = t * t;
        float t3 = t2 * t;
        float t4 = t3 * t;
        if (t >= 0.0 && t < 30.0)
          {
            res = -2.154537e-004;
          }
        else if (t >= 30.0 && t < 130.0)
          {
            res = -2.303956e-014 * t4 + 7.834799e-011 * t3 -
                1.724143e-008 * t2 + 8.396104e-007 * t - 2.276144e-004;
          }
        else if (t >= 130.0 && t < 293.0)
          {
            res = -1.223001e-011 * t3 + 1.532991e-008 * t2 -
                3.263667e-006 * t - 5.217231e-005;
          }
        else if (t >= 293.0 && t <= 1000.0)
          {
            res = -1.161022e-012 * t3 + 3.311476e-009 * t2 +
                1.124129e-006 * t - 5.844535e-004;
          }
        else res = 1.0e+100;
        mem_fence(CLK_LOCAL_MEM_FENCE);
        return res;
  }

float2 get_distance(float8 lattice, float4 hkl)    {
        float2 res;
        float4 basis = lattice.lo;
        float4 angles = lattice.hi;

        float4 cos_abg = cos(angles);
        float4 sin_abg = sin(angles);

        float V = basis.x * basis.y * basis.z *
            sqrt(ONE - pown(cos_abg.x,2) - pown(cos_abg.y,2) - pown(cos_abg.z,2) + TWO*cos_abg.x*cos_abg.y*cos_abg.z);
        float rbx = ONE / basis.x, rby = ONE / basis.y, rbz = ONE / basis.z;
        float d = V * rbx * rby * rbz /
            sqrt(pown(hkl.x*sin_abg.x*rbx,2) + pown(hkl.y*sin_abg.y*rby,2) + pown(hkl.z*sin_abg.z*rbz,2) +
                 2*hkl.x*hkl.y * (cos_abg.x*cos_abg.y - cos_abg.z) *rbx*rby +
                 2*hkl.x*hkl.z * (cos_abg.x*cos_abg.z - cos_abg.y) *rbx*rbz +
                 2*hkl.y*hkl.z * (cos_abg.y*cos_abg.z - cos_abg.x) *rby*rbz);
        float chiToF = -r0 * revPI / V;  // minus!
        mem_fence(CLK_LOCAL_MEM_FENCE);
        res = (float2)(d,chiToF);
        return res;
    }

float2 get_distance_Si(float temperature, float4 dhkl)    {
        float aSi = 5.419490 * (Si_dl_l(temperature) - Si_dl_l(273.15) + ONE);
        mem_fence(CLK_LOCAL_MEM_FENCE);
        float d = aSi/sqrt(dot(dhkl,dhkl));
        float chiToF = -r0 * revPI / pown(aSi,3);
        return (float2)(d,chiToF);
    }


float8 get_structure_factor_diamond(float E, float factDW,
                                  int4 hkl_i, float sinThetaOverLambda,
                                  const int maxEl, __global float* elements,
                                  __global float* f0cfs, __global float* E_vector,
                                  __global float* f1_vector, __global float* f2_vector)  {
        float8 res;
        float4 hkl;
        hkl.x = (float)hkl_i.x;
        hkl.y = (float)hkl_i.y;
        hkl.z = (float)hkl_i.z;
        hkl.w = 0;
        float2 diamondToFcc = cmp1 + exp_c(cmpi1 * halfPI * dot(hkl, ONE));
        float8 Fd = get_structure_factor_fcc(E, factDW,
                                  hkl_i, sinThetaOverLambda,
                                  maxEl, elements,
                                  f0cfs, E_vector,
                                  f1_vector, f2_vector);
        mem_fence(CLK_LOCAL_MEM_FENCE);
        float2 F0 = (Fd.lo).lo;
        float2 Fhkl = (Fd.lo).hi;
        float2 Fhkl_ = (Fd.hi).lo;
        res =(float8)(F0 * 2,
                         prod_c(Fhkl,diamondToFcc),
                         prod_c(Fhkl_,conj_c(diamondToFcc)),
                         cmp0);
        mem_fence(CLK_LOCAL_MEM_FENCE);
        return res;
  }

float8 get_structure_factor_general(float E, float factDW,
                                    int4 hkl_i, float sinThetaOverLambda,
                                    const int maxEl, __global float* elements,
                                    __global float* f0cfs, __global float* E_vector,
                                    __global float* f1_vector, __global float* f2_vector)    {
        int i;
        float4 hkl,xyz;
        float2 F0,Fhkl,Fhkl_,anomalousPart,fact,expiHr;
        hkl.x = (float)hkl_i.x;
        hkl.y = (float)hkl_i.y;
        hkl.z = (float)hkl_i.z;
        hkl.w = 0;
        F0 = cmp0; Fhkl = cmp0; Fhkl_ = cmp0;
        for (i=0;i<maxEl;i++)
            {
                anomalousPart = get_f1f2(E, i, round(elements[i*8+7]), E_vector, f1_vector, f2_vector);
                mem_fence(CLK_LOCAL_MEM_FENCE);
                F0 += elements[i*8+4] * (r2cmp(elements[i*8+5]) + anomalousPart) * factDW;
                fact = elements[i*8+4] * (r2cmp(get_f0(sinThetaOverLambda, i, f0cfs)) + anomalousPart) * factDW;
                mem_fence(CLK_LOCAL_MEM_FENCE);
                xyz = (float4)(elements[i*8],elements[i*8+1],elements[i*8+2],0);
                expiHr = exp_c((float2)(0, twoPI * dot(xyz, hkl)));
                Fhkl += prod_c(fact, expiHr);
                Fhkl_ += div_c(fact, expiHr);
                mem_fence(CLK_LOCAL_MEM_FENCE);
            }

        return (float8)(F0, Fhkl, Fhkl_, cmp0);
  }

float8 get_structure_factor_general_E(float E, float factDW,
                                    int4 hkl_i, float sinThetaOverLambda,
                                    const int maxEl, __global float* elements,
                                    __global float* f0cfs, __global float2* f1f2)    {
        int i;
        float4 hkl,xyz;
        float2 F0,Fhkl,Fhkl_,anomalousPart,fact,expiHr;
        hkl.x = (float)hkl_i.x;
        hkl.y = (float)hkl_i.y;
        hkl.z = (float)hkl_i.z;
        hkl.w = 0;
        F0 = cmp0; Fhkl = cmp0; Fhkl_ = cmp0;
        for (i=0;i<maxEl;i++)
            {
                anomalousPart = f1f2[i];
                mem_fence(CLK_LOCAL_MEM_FENCE);
                F0 += elements[i*8+4] * (r2cmp(elements[i*8+5]) + anomalousPart) * factDW;
                fact = elements[i*8+4] * (r2cmp(get_f0(sinThetaOverLambda, i, f0cfs)) + anomalousPart) * factDW;
                mem_fence(CLK_LOCAL_MEM_FENCE);
                xyz = (float4)(elements[i*8],elements[i*8+1],elements[i*8+2],0);
                expiHr = exp_c((float2)(0, twoPI * dot(xyz, hkl)));
                Fhkl += prod_c(fact, expiHr);
                Fhkl_ += div_c(fact, expiHr);
                mem_fence(CLK_LOCAL_MEM_FENCE);
            }

        return (float8)(F0, Fhkl, Fhkl_, cmp0);
  }



float2 for_one_polarization(float polFactor,
                             float2 chih, float2 chih_, float2 chi0,
                             float k02, float k0s, float kHs,
                             float2 alpha, float b, float thickness, int2 geom)  {
            float2 im1 = (float2)(0, 1);
            float2 ra, rb;
            float2 delta = sqrt_c(sqr_c(alpha) + polFactor * polFactor / b *
                                    prod_c(chih, chih_));

            float t = thickness * (float)1e7;
            float2 L = t * delta * k02 * HALF / kHs;

            if (geom.lo == 1) //Bragg
              {
                if (geom.hi == 1) //transmitted
                  {
                    ra = prod_c(rec_c(cos_c(L) - prod_c(prod_c(im1, alpha), div_c(sin_c(L),delta))),
                        exp_c(prod_c(im1,chi0 - alpha * b) * k02 * t * HALF / k0s));
                  }
                else // reflected
                  {
                    if (thickness == 0 || thickness > HALF) // is None:  # thick Bragg
                      {
                        ra = div_c(chih * polFactor, alpha + delta);
                        float2 ad = alpha - delta;
                        if (abs_c(ad) == 0) ad = (float2)(1e-100, 0);
                        rb = div_c(chih * polFactor, ad);

                        if (isnan(abs_c(ra)) || (abs_c(rb) < abs_c(ra))) ra = rb;
                      }
                    else
                    {
                    ra = polFactor * div_c(chih,(alpha + div_c(prod_c(im1,delta),tan_c(L))));
                    }
                  }
              }
            else  // Laue
              {
                if (geom.hi == 1) //transmitted
                  {
                    ra = prod_c(cos_c(L) + prod_c(prod_c(im1, alpha), div_c(sin_c(L),delta)),
                          exp_c(prod_c(im1,chi0 - alpha * b) * k02 * t * HALF / k0s));
                  }
                else
                  {
                    ra = prod_c(div_c(prod_c(chih * polFactor,sin_c(L)), delta),
                        exp_c(prod_c(im1, chi0 - alpha * b) * k02 * t * HALF / k0s));
                  }
              }
            if (geom.hi == 0) ra /= sqrt(fabs(b));
            return ra;
  }


float get_Bragg_angle(float E, float d)  {
        return asin(ch / (2 * d * E));
  }

float get_dtheta_symmetric_Bragg(float E, float d, int4 hkl,
                               float chiToF, float factDW,
                               const int maxEl, __global float* elements,
                               __global float* f0cfs, __global float* E_vector,
                               __global float* f1_vector, __global float* f2_vector)  {
        float8 F = get_structure_factor_general(E, factDW, hkl, HALF/d,
                                             maxEl, elements, f0cfs, E_vector, f1_vector, f2_vector);
        mem_fence(CLK_LOCAL_MEM_FENCE);
        float2 chi0 = (F.lo).lo * chiToF * pown(ch/E, 2);
        return (chi0 / sin(2 * get_Bragg_angle(E, d))).lo;
  }

float get_dtheta_symmetric_Bragg_E(float E, float d, int4 hkl,
                               float chiToF, float factDW,
                               const int maxEl, __global float* elements,
                               __global float* f0cfs, __global float2* f1f2)  {
        float8 F = get_structure_factor_general_E(E, factDW, hkl, HALF / d,
                                             maxEl, elements, f0cfs, f1f2);
        mem_fence(CLK_LOCAL_MEM_FENCE);
        float2 chi0 = (F.lo).lo * chiToF * pown(ch/E, 2);
        return (chi0/sin(2*get_Bragg_angle(E, d))).lo;
  }

float get_dtheta(float E, float d, int4 hkl,
                   float chiToF, float factDW,
                   const int maxEl, __global float* elements,
                   __global float* f0cfs, __global float* E_vector,
                   __global float* f1_vector, __global float* f2_vector,
                  float alpha, int2 geom)  {
        float symm_dt = get_dtheta_symmetric_Bragg(E, d,
                                                    hkl, chiToF, factDW,
                                                    maxEl, elements,
                                                    f0cfs, E_vector,
                                                    f1_vector, f2_vector);
        float thetaB = get_Bragg_angle(E, d);
        float geom_factor = geom.lo == 1 ? -ONE : ONE;
        float gamma0 = sin(thetaB + alpha);
        float gammah = geom_factor * sin(thetaB - alpha);
        float osqg0 = sqrt(ONE - gamma0*gamma0);
        return -(geom_factor*gamma0 - geom_factor*sqrt(gamma0*gamma0 +
                 geom_factor*(gamma0 - gammah) * osqg0 * symm_dt)) / osqg0;
  }


float get_dtheta_E(float E, float d, int4 hkl,
                   float chiToF, float factDW,
                   const int maxEl, __global float* elements,
                   __global float* f0cfs, __global float2* f1f2,
                  float alpha, int2 geom)  {
        float symm_dt = get_dtheta_symmetric_Bragg_E(E, d,
                                                      hkl, chiToF, factDW,
                                                      maxEl, elements,
                                                      f0cfs, f1f2);
        float thetaB = get_Bragg_angle(E, d);
        float geom_factor = geom.lo == 1 ? -ONE : ONE;
        float gamma0 = sin(thetaB + alpha);
        float gammah = geom_factor * sin(thetaB - alpha);
        float osqg0 = sqrt(ONE - gamma0*gamma0);
        return -(geom_factor*gamma0 - geom_factor*sqrt(gamma0*gamma0 +
                 geom_factor*(gamma0 - gammah) * osqg0 * symm_dt)) / osqg0;
  }

float4 get_amplitude_material(float E, int kind, float2 refrac_n, float beamInDotNormal,
                                float thickness, int fromVacuum)  {
    float2 n1, n2, n12s, rs, rp, p2, tf;
    float cosAlpha, sinAlpha;
    float2 n1cosAlpha, n2cosAlpha, n1cosBeta, n2cosBeta, cosBeta;
    if ((kind == 2) || (kind == 5))
        return (float4)(cmp1, cmp1);
    //n = self.get_refractive_index(E)
    if (fromVacuum > 0)
    {
        n1 = cmp1;
        n2 = refrac_n;
    }
    else
    {
        n1 = refrac_n;
        n2 = cmp1;
    }
    cosAlpha = fabs(beamInDotNormal);
    sinAlpha = sqrt(ONE - beamInDotNormal * beamInDotNormal);
    if (isnan(sinAlpha)) sinAlpha = 0.;
    n1cosAlpha = n1 * cosAlpha;
    n2cosAlpha = n2 * cosAlpha;
    n12s = div_c(n1, n2) * sinAlpha;
    cosBeta = sqrt_c(cmp1 - sqr_c(n12s));
    n2cosBeta = prod_c(n2, cosBeta);
    n1cosBeta = prod_c(n1, cosBeta);
    if (kind < 3)  // reflectivity
    {
        rs = div_c((n1cosAlpha - n2cosBeta), (n1cosAlpha + n2cosBeta));
        rp = div_c((n2cosAlpha - n1cosBeta),
                   (n2cosAlpha + n1cosBeta));
        if (kind == 1)
        {
            p2 = exp_c(E * thickness * (float)1e7 / chbar *
                        prod_c(TWO * cmpi1, n2cosBeta));
            rs = prod_c(rs, div_c((cmp1 - p2),
                                  (cmp1 - prod_c(sqr_c(rs), p2))));
            rp = prod_c(rp, div_c((cmp1 - p2),
                                  (cmp1 - prod_c(sqr_c(rp), p2))));
        }
    }
    else if (kind > 2)  // transmittivity
    {
        tf = sqrt(
            (prod_c(n2cosBeta, conj_c(n1))).s0 / cosAlpha) / abs_c(n1);
        rs = div_c((TWO * tf * n1cosAlpha), (n1cosAlpha + n2cosBeta));
        rp = div_c((TWO * tf * n1cosAlpha), (n2cosAlpha + n1cosBeta));
    }
    return (float4)(rs, rp); //, abs(n.imag) * E / chbar * 2e8  # 1/cm
}

float4 get_amplitude_internal(float E, float d, int4 hkl,
                               float chiToF, float factDW,
                               float beamInDotNormal,
                               float beamOutDotNormal,
                               float beamInDotHNormal,
                               float thickness, int2 geom,
                               const int maxEl,
                               __global float* elements,
                               __global float* f0cfs,
                               __global float* E_vector,
                               __global float* f1_vector,
                               __global float* f2_vector)  {
    float waveLength = ch / E;
    float k = twoPI / waveLength;
    float k0s = -beamInDotNormal * k;
    float kHs = -beamOutDotNormal * k;
    float revd = ONE / d;
    float b = k0s / kHs;
    float k0H = fabs(beamInDotHNormal) * (twoPI * revd) * k;
    float k02 = k * k;
    float H2 = pown(twoPI * revd, 2);

    float8 F = get_structure_factor_general(E, factDW, hkl, HALF * revd,
                               maxEl, elements, f0cfs, E_vector, f1_vector, 
                               f2_vector);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    float2 F0 = (F.lo).lo;
    float2 Fhkl = (F.lo).hi;
    float2 Fhkl_ = (F.hi).lo;
    float lambdaSquare = pown(waveLength, 2);
    float chiToFlambdaSquare = chiToF * lambdaSquare;
    float2 chi0 = conj_c(F0) * chiToFlambdaSquare;
    float2 chih = conj_c(Fhkl) * chiToFlambdaSquare;
    float2 chih_ = conj_c(Fhkl_) * chiToFlambdaSquare;
    float2 alpha = r2cmp((HALF*H2 - k0H) / k02) + chi0 * HALF * (ONE / b - ONE);
    float2 curveS = for_one_polarization(ONE,
                                chih, chih_, chi0,
                                k02, k0s, kHs,
                                alpha, b,
                                thickness, geom);  //# s polarization
    mem_fence(CLK_LOCAL_MEM_FENCE);
    float2 curveP = for_one_polarization(cos(TWO * get_Bragg_angle(E, d)),
                                chih, chih_, chi0,
                                k02, k0s, kHs,
                                alpha, b,
                                thickness, geom);  //# p polarization
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return (float4)(curveS, curveP);//  # , phi.real
}

float4 get_amplitude_internal_E(float E, float d, int4 hkl,
                               float chiToF, float factDW,
                               float beamInDotNormal,
                               float beamOutDotNormal,
                               float beamInDotHNormal,
                               float thickness, int2 geom,
                               const int maxEl,
                               __global float* elements,
                               __global float* f0cfs,
                               __global float2* f1f2)  {
    float waveLength = ch / E;
    float k = twoPI / waveLength;
    float k0s = -beamInDotNormal * k;
    float kHs = -beamOutDotNormal * k;
    float revd = ONE / d;
    float b = k0s / kHs;
    float k0H = fabs(beamInDotHNormal) * (twoPI * revd) * k;
    float k02 = k * k;
    float H2 = pown(twoPI * revd, 2);

    float8 F = get_structure_factor_general_E(E, factDW, hkl, HALF * revd,
                               maxEl, elements, f0cfs, f1f2);

    mem_fence(CLK_LOCAL_MEM_FENCE);
    float2 F0 = (F.lo).lo;
    float2 Fhkl = (F.lo).hi;
    float2 Fhkl_ = (F.hi).lo;
    float lambdaSquare = waveLength * waveLength;
    float chiToFlambdaSquare = chiToF * lambdaSquare;
    float2 chi0 = conj_c(F0) * chiToFlambdaSquare;
    float2 chih = conj_c(Fhkl) * chiToFlambdaSquare;
    float2 chih_ = conj_c(Fhkl_) * chiToFlambdaSquare;
    float2 alpha = r2cmp((HALF*H2 - k0H)/k02) + chi0 * HALF * (1/b - 1);
    float2 curveS = for_one_polarization(ONE,
                                chih, chih_, chi0,
                                k02, k0s, kHs,
                                alpha, b,
                                thickness, geom);  //# s polarization
    mem_fence(CLK_LOCAL_MEM_FENCE);
    float2 curveP = for_one_polarization(cos(TWO * get_Bragg_angle(E, d)),
                                chih, chih_, chi0,
                                k02, k0s, kHs,
                                alpha, b,
                                thickness, geom);  //# p polarization
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return (float4)(curveS, curveP);//  # , phi.real
}


float4 get_amplitude_multilayer_internal(const int npairs,
                                            float2 rbs_si,
                                            float2 rbs_pi,
                                            float2 rtb_si,
                                            float2 rtb_pi,
                                            float2 rvt_si,
                                            float2 rvt_pi,
                                            float2 p2ti,
                                            float2 p2bi)  {
    int i;
    float2 rij_s, rij_p, p2i, rj_s, rj_p, rj2i, ri_si, ri_pi;
    rj_s = rbs_si;
    rj_p = rbs_pi;
    int lsw = -1;

    for (i=2*npairs-1;i>0;i--)
    {
        lsw = -lsw;
        rij_s = lsw * rtb_si;
        rij_p = lsw * rtb_pi;
        p2i = (lsw + ONE) * p2bi * HALF - (lsw - ONE) * p2ti * HALF;

        rj2i = prod_c(rj_s, p2i);

        ri_si = div_c((rij_s + rj2i),
                (cmp1 + prod_c(rij_s, rj2i)));
        rj2i = prod_c(rj_p, p2i);
        ri_pi = div_c((rij_p + rj2i),
                (cmp1 + prod_c(rij_p, rj2i)));
        rj_s = ri_si;
        rj_p = ri_pi;
    }

    rij_s = rvt_si;
    rij_p = rvt_pi;

    p2i = p2ti;
    rj2i = prod_c(rj_s,p2i);
    ri_si = div_c((rij_s + rj2i),
                    (cmp1 + prod_c(rij_s, rj2i)));
    rj2i = prod_c(rj_p,p2i);
    ri_pi = div_c((rij_p + rj2i),
                    (cmp1 + prod_c(rij_p, rj2i)));
    return (float4)(ri_si, ri_pi);
}

float4 get_amplitude_graded_multilayer_internal(const int npairs,
                                            float2 rbs_si,
                                            float2 rbs_pi,
                                            float2 rtb_si,
                                            float2 rtb_pi,
                                            float2 rvt_si,
                                            float2 rvt_pi,
                                            float2 qti,
                                            float2 qbi,
										__global float* dti,
										__global float* dbi)  {
    int i;
    float2 rij_s, rij_p, p2i, rj_s, rj_p, rj2i, ri_si, ri_pi;
	float2 p2bi, p2ti;
    rj_s = rbs_si;
    rj_p = rbs_pi;
    int lsw = -1;
    for (i=2*npairs-1;i>0;i--)
    {
        lsw = -lsw;
        rij_s = lsw * rtb_si;
        rij_p = lsw * rtb_pi;

		if (lsw>0) {
			//p2b
			p2bi = exp_c(prod_c(cmpi1, dbi[i/2] * qbi));
            p2i = p2bi;
		}
		else {//p2t
			p2ti = exp_c(prod_c(cmpi1, dti[i/2] * qti));
            p2i = p2ti;
		}
        rj2i = prod_c(rj_s, p2i);

        ri_si = div_c((rij_s + rj2i),
                (cmp1 + prod_c(rij_s, rj2i)));
        rj2i = prod_c(rj_p, p2i);
        ri_pi = div_c((rij_p + rj2i),
                (cmp1 + prod_c(rij_p, rj2i)));
        rj_s = ri_si;
        rj_p = ri_pi;
    }

    rij_s = rvt_si;
    rij_p = rvt_pi;
    p2i = exp_c(prod_c(cmpi1, dti[0] * qti));
    rj2i = prod_c(rj_s,p2i);
    ri_si = div_c((rij_s + rj2i),
                    (cmp1 + prod_c(rij_s, rj2i)));
    rj2i = prod_c(rj_p,p2i);
    ri_pi = div_c((rij_p + rj2i),
                    (cmp1 + prod_c(rij_p, rj2i)));
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return (float4)(ri_si, ri_pi);
}

float4 get_amplitude_graded_multilayer_internal_tran(
        const int npairs,
        const float dsi,
        float2 rvt_si,
        float2 rvt_pi,
        float2 tvt_si,
        float2 tvt_pi,
        float2 rbs_si,
        float2 rbs_pi,
        float2 tbs_si,
        float2 tbs_pi,
        float2 rsv_si,
        float2 rsv_pi,
        float2 tsv_si,
        float2 tsv_pi,
        float2 rbt_si,
        float2 rbt_pi,
        float2 tbt_si,
        float2 tbt_pi,
        float2 rtb_si,
        float2 rtb_pi,
        float2 ttb_si,
        float2 ttb_pi,
        float2 qti,
        float2 qbi,
        float2 qsi,
        __global float* dti,
		__global float* dbi)  {
    int i;
    float2 rij_s, rij_p, tij_s, tij_p;
    float2 rj_s, rj_p, tj_s, tj_p;
    float2 ri_si, ri_pi, ti_si, ti_pi;
	 float2 iQT, p1i, p2i, rj2i, tj1i;

    rj_s = rsv_si;
    rj_p = rsv_pi;
    tj_s = tsv_si;
    tj_p = tsv_pi;

    // Include the vacuum-to-top interface (i == 0) in the transmission.
    for (i=2*npairs;i>=0;i--)
    {
        if (i%2 == 0) {
            if (i == 0) {  // topmost layer
                rij_s = rvt_si;
                rij_p = rvt_pi;
                tij_s = tvt_si;
                tij_p = tvt_pi;
                iQT = qti * dti[i/2];
            } else if (i == 2*npairs) {  // substrate
                rij_s = rbs_si;
                rij_p = rbs_pi;
                tij_s = tbs_si;
                tij_p = tbs_pi;
                iQT = qsi * dsi;
            } else {
                rij_s = rbt_si;
                rij_p = rbt_pi;
                tij_s = tbt_si;
                tij_p = tbt_pi;
                iQT = qti * dti[i/2];
            }
        } else {
            rij_s = rtb_si;
            rij_p = rtb_pi;
            tij_s = ttb_si;
            tij_p = ttb_pi;
            iQT = qbi * dbi[i/2];
        }
        p1i = exp_c(prod_c(HALF*cmpi1, iQT));
        p2i = prod_c(p1i, p1i);

        rj2i = prod_c(rj_s, p2i);
        tj1i = prod_c(tj_s, p1i);
        ri_si = div_c((rij_s + rj2i), (cmp1 + prod_c(rij_s, rj2i)));
        ti_si = div_c(prod_c(tij_s, tj1i), (cmp1 + prod_c(rij_s, rj2i)));
        
        rj2i = prod_c(rj_p, p2i);
        tj1i = prod_c(tj_p, p1i);
        ri_pi = div_c((rij_p + rj2i), (cmp1 + prod_c(rij_p, rj2i)));
        ti_pi = div_c(prod_c(tij_p, tj1i), (cmp1 + prod_c(rij_p, rj2i)));

        rj_s = ri_si;
        rj_p = ri_pi;
        tj_s = ti_si;
        tj_p = ti_pi;
    }

    mem_fence(CLK_LOCAL_MEM_FENCE);
    return (float4)(ti_si, ti_pi);
}

__kernel void get_amplitude(const int4 hkl,
                            const float factDW,
                            const float thickness,
                            const int geom_b,
                            const int maxEl,
                            __global float* BeamInDotNormal_gl,
                            __global float* BeamOutDotNormal_gl,
                            __global float* BeamInDotHNormal_gl,
                            __global float* Energy_gl,
                            __global float* IPDistance_gl,
                            __global float* ChiToF_gl,
                            __global float* elements,
                            __global float* f0cfs,
                            __global float* E_vector,
                            __global float* f1_vector,
                            __global float* f2_vector,
                            __global float2* refl_s,
                            __global float2* refl_p)  {
    unsigned int ii = get_global_id(0);
    float4 amplitudes;
    int2 geom;
    geom.lo = geom_b > 1 ? 1 : 0;
    geom.hi = (int)(fabs(remainder(geom_b,TWO)));
    amplitudes = get_amplitude_internal(Energy_gl[ii], IPDistance_gl[ii], hkl,
                               ChiToF_gl[ii], factDW,
                               BeamInDotNormal_gl[ii], BeamOutDotNormal_gl[ii],
                               BeamInDotHNormal_gl[ii],
                               thickness, geom, maxEl, elements,
                               f0cfs, E_vector,
                               f1_vector, f2_vector);
    refl_s[ii] = amplitudes.lo;
    refl_p[ii] = amplitudes.hi;
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void get_amplitude_multilayer(const int npairs,
                            __global float2* rbs_s,
                            __global float2* rbs_p,
                            __global float2* rtb_s,
                            __global float2* rtb_p,
                            __global float2* rvt_s,
                            __global float2* rvt_p,
                            __global float2* p2t,
                            __global float2* p2b,
                            __global float2* ri_s,
                            __global float2* ri_p)  {
    unsigned int ii = get_global_id(0);
    float4 amplitudes;
    amplitudes = get_amplitude_multilayer_internal(npairs,
                    rbs_s[ii], rbs_p[ii], rtb_s[ii], rtb_p[ii],
                    rvt_s[ii], rvt_p[ii], p2t[ii], p2b[ii]);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    ri_s[ii] = amplitudes.s01;
    ri_p[ii] = amplitudes.s23;
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void get_amplitude_graded_multilayer(const int npairs,
                            __global float2* rbs_s,
                            __global float2* rbs_p,
                            __global float2* rtb_s,
                            __global float2* rtb_p,
                            __global float2* rvt_s,
                            __global float2* rvt_p,
                            __global float2* qt_glo,
                            __global float2* qb_glo,
                            __global float* dti,
                            __global float* dbi,
                            __global float2* ri_s,
                            __global float2* ri_p)  {
    unsigned int ii = get_global_id(0);
    float4 amplitudes;
    amplitudes = get_amplitude_graded_multilayer_internal(npairs,
                    rbs_s[ii], rbs_p[ii], rtb_s[ii], rtb_p[ii],
                    rvt_s[ii], rvt_p[ii], qt_glo[ii], qb_glo[ii], dti, dbi);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    ri_s[ii] = amplitudes.s01;
    ri_p[ii] = amplitudes.s23;
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void get_amplitude_graded_multilayer_tran(
        const int npairs,
        const float dsi,
        __global float2* rvt_s,
        __global float2* rvt_p,
        __global float2* tvt_s,
        __global float2* tvt_p,
        __global float2* rbs_s,
        __global float2* rbs_p,
        __global float2* tbs_s,
        __global float2* tbs_p,
        __global float2* rsv_s,
        __global float2* rsv_p,
        __global float2* tsv_s,
        __global float2* tsv_p,
        __global float2* rbt_s,
        __global float2* rbt_p,
        __global float2* tbt_s,
        __global float2* tbt_p,
        __global float2* rtb_s,
        __global float2* rtb_p,
        __global float2* ttb_s,
        __global float2* ttb_p,
        __global float2* qt_glo,
        __global float2* qb_glo,
        __global float2* qs_glo,
        __global float* dti,
        __global float* dbi,
        __global float2* ti_s,
        __global float2* ti_p)  {
    unsigned int ii = get_global_id(0);
    float4 amplitudes;
    amplitudes = get_amplitude_graded_multilayer_internal_tran(
        npairs, dsi,
        rvt_s[ii], rvt_p[ii], tvt_s[ii], tvt_p[ii],
        rbs_s[ii], rbs_p[ii], tbs_s[ii], tbs_p[ii],
        rsv_s[ii], rsv_p[ii], tsv_s[ii], tsv_p[ii],
        rbt_s[ii], rbt_p[ii], tbt_s[ii], tbt_p[ii],
        rtb_s[ii], rtb_p[ii], ttb_s[ii], ttb_p[ii],
        qt_glo[ii], qb_glo[ii], qs_glo[ii], dti, dbi);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    ti_s[ii] = amplitudes.s01;
    ti_p[ii] = amplitudes.s23;
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void tt_laue_spherical_single(
                  const int nLayers,
                  const float2 Wgrad,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
      float2 C1, C2, C3, C4;
      float8 D0_line, Dh_line, Mvec;
      unsigned int ii = get_global_id(0);
      unsigned int iloc = ii*(nLayers+3);
      int i, j;
      C1 = (float2)(1,0) - W[ii];
      C2 = (float2)(1,0) - V[ii];
      C3 = (float2)(1,0) + W[ii];
      C4 = (float2)(1,0) + V[ii];

      float2 AB = prod_c(A[ii], B[ii]);

      D0_line = (float8)(prod_c(C4, C1),
                         prod_c(A[ii], C1),
                         AB,
                         prod_c(A[ii], C3));
      Dh_line = (float8)(prod_c(B[ii], C4),
                         AB,
                         prod_c(B[ii], C2),
                         prod_c(C3, C2));

      D0t[iloc] = (float2)(0.0, 0.0);
      Dht[iloc] = (float2)(0.0, 0.0);
      D0t[iloc+1] = (float2)(1.0, 0.0);
      Dht[iloc+1] = (float2)(0.0, 0.0);

      float2 EEr = rec_c(prod_c(C1, C2) - AB);

      for (i=0; i<nLayers-1; i++)
        {
          // i -- ordinary number of the layer
          D0t[iloc+i+3] = (float2)(0.0, 0.0);
          Dht[iloc+i+3] = (float2)(0.0, 0.0);

          for (j=0; j<i+2; j++)
            {
              // j -- ordinary number of the element in the layer
              Mvec = (float8)(D0t[iloc+j+1],
                               Dht[iloc+j+1],
                               D0t[iloc+j],
                               Dht[iloc+j]);
              D0t[iloc+j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
              Dht[iloc+j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
              //printf("Ray %i, Layer %i, Element %i\n", ii, i, j);
            }
//          D0[ii*(nLayers+1)+i] = D0t[iloc+i+1];
//          Dh[ii*(nLayers+1)+i] = Dht[iloc+i+1];
        }
      //if (ii==0) printf("Calculation completed\n");
      mem_fence(CLK_LOCAL_MEM_FENCE);
      for (i=0; i<(nLayers+1); i++)
        {
          D0[ii*(nLayers+1)+i] = D0t[iloc+i+1];
          Dh[ii*(nLayers+1)+i] = Dht[iloc+i+1];
        }
//    D0[ii] = D0t[iloc+nLayers-1];
//    Dh[ii] = Dht[iloc+nLayers-1];
}

__kernel void tt_laue_plain(
                  const int nLayers,
                  const float2 Wgrad,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
      float2 C1, C2, C3, C4, D0t, Dht;
      float8 D0_line, Dh_line, Mvec;
      unsigned int ii = get_global_id(0);

      int i;
      C1 = (float2)(1.0, 0.0) - W[ii];
      C2 = (float2)(1.0, 0.0) - V[ii];
      C3 = (float2)(1.0, 0.0) + W[ii];
      C4 = (float2)(1.0, 0.0) + V[ii];

      float2 AB = prod_c(A[ii], B[ii]);

      D0_line = (float8)(prod_c(C4, C1),
                          prod_c(A[ii], C1),
                          AB,
                          prod_c(A[ii], C3));
      Dh_line = (float8)(prod_c(B[ii], C4),
                          AB,
                          prod_c(B[ii], C2),
                          prod_c(C3, C2));

      D0t = (float2)(1.0, 0.0);
      Dht = (float2)(0.0, 0.0);

      float2 EEr = rec_c(prod_c(C1, C2) - AB);
      for (i=0; i<nLayers; i++) {
          Mvec = (float8)(D0t,
                           Dht,
                           D0t,
                           Dht);
          D0t = prod_c(EEr, dot_c4(D0_line, Mvec));
          Dht = prod_c(EEr, dot_c4(Dh_line, Mvec));
        }

      mem_fence(CLK_LOCAL_MEM_FENCE);
      D0[ii] = D0t;
      Dh[ii] = Dht;
}

__kernel void tt_laue_plain_bent(
                  const int nOfLayers,
//                  const float2 Wgrad,
                  __global float2 *Wgrad_global,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{

    float2 C1, C2, C3, C4, D0t, Dht, Aloc, Bloc, Wloc, Vloc, Wi, Wgrad;
    float8 D0_line, Dh_line, Mvec;
    float2 cOne = (float2)(1.0, 0.0);
    unsigned int ii = get_global_id(0);
    int i;
    
    Aloc = A[ii]; Bloc = B[ii]; Wloc = W[ii];
    Vloc = V[ii];
    Wgrad = Wgrad_global[ii];
    float2 AB = prod_c(Aloc, Bloc);
    C2 = cOne - Vloc;
    C4 = cOne + Vloc;

    float2 BC2 = prod_c(Bloc, C2);
    float2 BC4 = prod_c(Bloc, C4);

    D0t = cOne;
    Dht = (float2)(0.0, 0.0);

      for (i=0; i<nOfLayers; i++) {
          Wi = (i == 0) ? Wloc : Wloc + Wgrad*((float)i - HALF);
          C1 = cOne - Wi;
          C3 = cOne + Wi;

          D0_line = (float8)(prod_c(C4, C1),
                              prod_c(Aloc, C1),
                              AB,
                              prod_c(Aloc, C3));
          Dh_line = (float8)(BC4,
                              AB,
                              BC2,
                              prod_c(C3, C2));

          float2 EEr = rec_c(prod_c(C1, C2) - AB);
          Mvec = (float8)(D0t,
                           Dht,
                           D0t,
                           Dht);
          D0t = prod_c(EEr, dot_c4(D0_line, Mvec));
          Dht = prod_c(EEr, dot_c4(Dh_line, Mvec));
        }

      mem_fence(CLK_LOCAL_MEM_FENCE);
      D0[ii] = D0t;
      Dh[ii] = Dht;
}

/*
__kernel void tt_bragg_plain_single(
                  const int nLayers,
                  const float2 Wgrad,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
      float2 C1, C2, C3, C4, D0t, Dht;
      float8 D0_line, Dh_line, Mvec;
      unsigned int ii = get_global_id(0);

      int i;
      C1 = (float2)(1.0, 0.0) - W[ii];
      C2 = (float2)(1.0, 0.0) - V[ii];
      C3 = (float2)(1.0, 0.0) + W[ii];
      C4 = (float2)(1.0, 0.0) + V[ii];

      float2 AB = prod_c(A[ii], B[ii]);

      D0_line = (float8)(prod_c(C4, C1),
                          prod_c(A[ii], C1),
                          AB,
                          prod_c(A[ii], C3));
      Dh_line = (float8)(prod_c(B[ii], C4),
                          AB,
                          prod_c(B[ii], C2),
                          prod_c(C3, C2));

      D0t = (float2)(1.0, 0.0);
      Dht = (float2)(0.0, 0.0);

      float2 EEr = rec_c(prod_c(C1, C2) - AB);
      for (i=0; i<nLayers; i++) {
          Mvec = (float8)(D0t,
                           Dht,
                           D0t,
                           Dht);
          D0t = prod_c(EEr, dot_c4(D0_line, Mvec));
          Dht = prod_c(EEr, dot_c4(Dh_line, Mvec));
        }

      mem_fence(CLK_LOCAL_MEM_FENCE);
      D0[ii] = D0t;
      Dh[ii] = Dht;
}
*/
__kernel void tt_bragg_plain(
                  const int nLayers,
                  const float2 Wgrad,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
//                  __global float2 *Dh_pic
                  )
{
    int arrSize = PRIVATELAYERS;
    __private float2 D0Arr[PRIVATELAYERS+1];
    __private float2 DhArr[PRIVATELAYERS+1];
    float2 C1,C2,C3,C4;
    float8 D0_line, Dh_line, Mvec;
    int diff, stripeWidth, stripeHeight;

    unsigned int ii = get_global_id(0);
    int i, j, n;
    unsigned int cnt_loc = ii * (nLayers+1);
    C1 = (float2)(1,0) - W[ii];
    C2 = (float2)(1,0) - V[ii];
    C3 = (float2)(1,0) + W[ii];
    C4 = (float2)(1,0) + V[ii];

    float2 AB = prod_c(A[ii], B[ii]);
    D0_line = (float8)(prod_c(C4, C1),
                        prod_c(A[ii], C1),
                        AB,
                        prod_c(A[ii], C3));
    Dh_line = (float8)(prod_c(B[ii], C4),
                        AB,
                        prod_c(B[ii], C2),
                        prod_c(C3, C2));
    float2 EEr = rec_c(prod_c(C1, C2) - AB);

    D0t[cnt_loc] = (float2)(0.0, 0.0);
    Dht[cnt_loc] = (float2)(0.0, 0.0);

    int nStripes = ceil((float)nLayers/(float)arrSize);

    for (n=0; n<nStripes; n++) {
        diff = nLayers - n*arrSize;
        stripeWidth = min(arrSize, diff);
        stripeHeight = n*arrSize;
        for (j=1; j<stripeWidth+1; j++) {
            D0Arr[j] = (float2)(0.0, 0.0);
            DhArr[j] = (float2)(0.0, 0.0);
            }
        //Parallel propagation
        for (i=0; i<stripeHeight; i++) {

            D0Arr[0] = D0t[cnt_loc+i];
            DhArr[0] = Dht[cnt_loc+i];
            for (j=0; j<stripeWidth; j++) {
                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+i] = DhArr[stripeWidth];
            }
        //Triangular propagation
        for (i=0; i<stripeWidth; i++) {
            D0Arr[i] = (float2)(1.0, 0.0);
            DhArr[i] = (float2)(0.0, 0.0);
            for (j=i; j<stripeWidth; j++) {
                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+stripeHeight+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+stripeHeight+i] = DhArr[stripeWidth];
            }
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
//    if (ii==0) printf("Finally writing Dh=%v2g from Dht[%i]\n", Dht[cnt_loc+nLayers-1], cnt_loc+nLayers-1);
    Dh[ii] = Dht[cnt_loc+nLayers-1];
    D0[ii] = D0t[cnt_loc+nLayers-1];
}

// Below is heavily refactored and optimized code inherited from pyTTE
// https://github.com/aripekka/pyTTE

float strain_term(float z,
                  float thickness,
                  float4 coeffs,  // coeff1, coeff2, invR1, cot_alpha0
                  float4 scap    // sinphi*cosa, sinphi*sina, cosphi*cosa, cosphi*sina
                  ) {
    float xR1 = -z*coeffs.s2*coeffs.s3;
    float zt2 = z; //+HALF*thickness;
    float duh_dsh = zt2*(scap.s1*coeffs.s1 - scap.s0*coeffs.s2 + scap.s3*coeffs.s0)
                + xR1*(scap.s2 - scap.s1);
//    float duh_dsh = -scap.s0*coeffs.s2*zt2 + scap.s1*(-xR1 + coeffs.s1*zt2)
//                + scap.s2*xR1 + scap.s3*coeffs.s0*zt2;
    return duh_dsh; // h*gammah moved to beta sum, level up
}

float4 ksi_prime(float Cpol,
                float4 ksi,
                float2 c0_strain,
                float2 cb_step,
                float2 ch_step) {

    float2 ksi2_sigma = prod_c(ksi.xy, ksi.xy);
    float2 ksi2_pi = prod_c(ksi.zw, ksi.zw);
    float2 ksi_sigma = prod_c(c0_strain, ksi.xy) + prod_c(cb_step, ksi2_sigma) + ch_step;
    float2 ksi_pi = prod_c(c0_strain, ksi.zw) + prod_c(cb_step*Cpol, ksi2_pi) + ch_step*Cpol;
    return (float4)(-ksi_sigma.y, ksi_sigma.x, -ksi_pi.y, ksi_pi.x);
}

float8 d0h_prime(float Cpol,
                float8 d0h,
                float2 c0_strain,
                float2 cb_step,
                float2 ch_step,
                float2 g0_step) {

    float2 dh2_sigma = prod_c(d0h.s01, d0h.s01);
    float2 dh_out_sigma = prod_c(cb_step, dh2_sigma) + prod_c(c0_strain, d0h.s01) + ch_step;
    float2 d0_out_sigma = prod_c(g0_step+prod_c(cb_step, d0h.s01), d0h.s23);

    float2 dh2_pi = prod_c(d0h.s45, d0h.s45);
    float2 dh_out_pi = prod_c(cb_step*Cpol, dh2_pi) + ch_step*Cpol + prod_c(c0_strain, d0h.s45);
    float2 d0_out_pi = prod_c(g0_step+prod_c(cb_step*Cpol, d0h.s45), d0h.s67);

    return (float8)(-dh_out_sigma.y, dh_out_sigma.x,
                    d0_out_sigma.y, -d0_out_sigma.x,
                    -dh_out_pi.y, dh_out_pi.x,
                    d0_out_pi.y, -d0_out_pi.x);
}

float4 ksi_next_rk4(
                float zstep,
                float Cpol,
                float4 ksi,
                float2 ksi_z,
                float2 ksi_h,
                float2 cb,
                float2 ch) {

    float4 k1, k2, k3, k4;

    k1 = ksi_prime(Cpol, ksi, ksi_z, cb, ch);
    k2 = ksi_prime(Cpol, ksi + zstep*k1*HALF, ksi_z+ksi_h, cb, ch);
    k3 = ksi_prime(Cpol, ksi + zstep*k2*HALF, ksi_z+ksi_h, cb, ch);
    k4 = ksi_prime(Cpol, ksi + zstep*k3, ksi_z + TWO*ksi_h, cb, ch);

    return (float4)(ksi + zstep*(k1 + TWO*k2 + TWO*k3 + k4)*REVSIX);
}

// Dormand-Prince b5 - b4. Each k already includes the signed depth step.
// Form the complex defect before adding the state. Near a zero of D0 the
// spacing of the rounded |Dh/D0| values can exceed the FP32 tolerance.
static inline float pytte_rk_error(float4 k1, float4 k3, float4 k4,
                                  float4 k5, float4 k6, float4 k7) {
    const float4 delta = k1*(float)(71./57600.) - k3*(float)(71./16695.)
                       + k4*(float)(71./1920.) - k5*(float)(17253./339200.)
                       + k6*(float)(22./525.) - k7*(float)(1./40.);
    return max(abs_c(delta.xy), abs_c(delta.zw));
}

// Kahan summation of accepted depth steps. The accumulated depth is
// z - correction, including the residual when clipping the last step.
static inline void pytte_advance_depth(float *z, float *correction, float step) {
    const float increment = step - *correction;
    const float next = *z + increment;
    *correction = (next - *z) - increment;
    *z = next;
}

float4 ksi_next_rkdp(
                float z,
                float zstep,
                float cz0,
                float *rk_error,
                float Cpol,
                float4 ksi,
                float2 strain_z0,
                float2 cb,
                float2 ch) {

    float4 k1, k2, k3, k4, k5, k6, k7, ksi_new5;
    float2 strain_z;

    strain_z = strain_z0 + (float2)(cz0*(z), 0);
    k1 = zstep * ksi_prime(Cpol, ksi, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[0]), 0);
    k2 = zstep * ksi_prime(Cpol, ksi + k1*cy_dp[0][0], strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[1]), 0);
    k3 = zstep * ksi_prime(Cpol, ksi + k1*cy_dp[1][0] + k2*cy_dp[1][1], strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[2]), 0);
    k4 = zstep * ksi_prime(Cpol, ksi + k1*cy_dp[2][0] + k2*cy_dp[2][1] + k3*cy_dp[2][2], strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[3]), 0);
    k5 = zstep * ksi_prime(Cpol, ksi + k1*cy_dp[3][0] + k2*cy_dp[3][1] + k3*cy_dp[3][2] + k4*cy_dp[3][3], strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    k6 = zstep * ksi_prime(Cpol, ksi + k1*cy_dp[4][0] + k2*cy_dp[4][1] + k3*cy_dp[4][2] + k4*cy_dp[4][3] + k5*cy_dp[4][4], strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    ksi_new5 = ksi + k1*cy_dp[5][0] + k3*cy_dp[5][2] + k4*cy_dp[5][3] + k5*cy_dp[5][4] + k6*cy_dp[5][5];
    k7 = zstep * ksi_prime(Cpol, ksi_new5, strain_z, cb, ch);
    *rk_error = pytte_rk_error(k1, k3, k4, k5, k6, k7);

    return ksi_new5;
}

float4 ksi_next_rkdp_(
                float z,
                float zstep,
                float cz0,
                float *rk_error,
                float Cpol,
                float4 ksi,
                float2 strain_z0,
                float2 cb,
                float2 ch) {

    float4 k1, k2, k3, k4, k5, k6, k7, ksi_new5;
    float2 strain_z;

    strain_z = strain_z0 + (float2)(cz0*(z), 0);
    k1 = zstep * ksi_prime(Cpol, ksi, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep/5), 0);
    k2 = zstep * ksi_prime(Cpol, ksi + k1/5, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+3*zstep/10), 0);
    k3 = zstep * ksi_prime(Cpol, ksi + 3*k1/40 + 9*k2/40, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+4*zstep/5), 0);
    k4 = zstep * ksi_prime(Cpol, ksi + 44*k1/45 - 56*k2/15 + 32*k3/9, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+8*zstep/9), 0);
    k5 = zstep * ksi_prime(Cpol, ksi + 19372*k1/6561 - 25360*k2/2187 + 64448*k3/6561 - 212*k4/729, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    k6 = zstep * ksi_prime(Cpol, ksi + 9017*k1/3168 - 355*k2/33 + 46732*k3/5247 + 49*k4/176 - 5103*k5/18656, strain_z, cb, ch);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    ksi_new5 = ksi + 35*k1/384 + 500*k3/1113 + 125*k4/192 - 2187*k5/6784 + 11*k6/84;
    k7 = zstep * ksi_prime(Cpol, ksi_new5, strain_z, cb, ch);
    *rk_error = pytte_rk_error(k1, k3, k4, k5, k6, k7);

    return ksi_new5;
}

float8 d0h_next_rk4(float zstep,
                float Cpol,
                float8 d0h,
                float2 strain_z,
                float2 strain_h,
                float2 cb,
                float2 ch,
                float2 g0) {

    float halfStep = HALF * zstep;
    float8 k1, k2, k3, k4;

    k1 = d0h_prime(Cpol, d0h, strain_z, cb, ch, g0);
    k2 = d0h_prime(Cpol, d0h + zstep*k1*HALF, strain_z+strain_h, cb, ch, g0);
    k3 = d0h_prime(Cpol, d0h + zstep*k2*HALF, strain_z+strain_h, cb, ch, g0);
    k4 = d0h_prime(Cpol, d0h + zstep*k3, strain_z + TWO*strain_h, cb, ch, g0);

    return (float8)(d0h + zstep*(k1 + TWO*k2 + TWO*k3 + k4)*REVSIX);
}

float8 d0h_next_rkdp(
                float z,
                float zstep,
                float cz0,
                float *rk_error,
                float Cpol,
                float8 d0h,
                float2 strain_z0,
                float2 cb,
                float2 ch,
                float2 g0) {

    float8 k1, k2, k3, k4, k5, k6, k7, d0h_new5;
    float2 strain_z;

    strain_z = strain_z0 + (float2)(cz0*(z), 0);
    k1 = zstep * d0h_prime(Cpol, d0h, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[0]), 0);
    k2 = zstep * d0h_prime(Cpol, d0h + k1*cy_dp[0][0], strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[1]), 0);
    k3 = zstep * d0h_prime(Cpol, d0h + k1*cy_dp[1][0] + k2*cy_dp[1][1], strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[2]), 0);
    k4 = zstep * d0h_prime(Cpol, d0h + k1*cy_dp[2][0] + k2*cy_dp[2][1] + k3*cy_dp[2][2], strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep*cx_dp[3]), 0);
    k5 = zstep * d0h_prime(Cpol, d0h + k1*cy_dp[3][0] + k2*cy_dp[3][1] + k3*cy_dp[3][2] + k4*cy_dp[3][3], strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    k6 = zstep * d0h_prime(Cpol, d0h + k1*cy_dp[4][0] + k2*cy_dp[4][1] + k3*cy_dp[4][2] + k4*cy_dp[4][3] + k5*cy_dp[4][4], strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    d0h_new5 = d0h + k1*cy_dp[5][0] + k3*cy_dp[5][2] + k4*cy_dp[5][3] + k5*cy_dp[5][4] + k6*cy_dp[5][5];
    k7 = zstep * d0h_prime(Cpol, d0h_new5, strain_z, cb, ch, g0);
    *rk_error = pytte_rk_error(k1.s0145, k3.s0145, k4.s0145,
                               k5.s0145, k6.s0145, k7.s0145);

    return d0h_new5;
}
            
float8 d0h_next_rkdp_(
                float z,
                float zstep,
                float cz0,
                float *rk_error,
                float Cpol,
                float8 d0h,
                float2 strain_z0,
                float2 cb,
                float2 ch,
                float2 g0) {

    float8 k1, k2, k3, k4, k5, k6, k7, d0h_new5;
    float2 strain_z;

    strain_z = strain_z0 + (float2)(cz0*(z), 0);
    k1 = zstep * d0h_prime(Cpol, d0h, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep/5), 0);
    k2 = zstep * d0h_prime(Cpol, d0h + k1/5, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+3*zstep/10), 0);
    k3 = zstep * d0h_prime(Cpol, d0h + 3*k1/40 + 9*k2/40, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+4*zstep/5), 0);
    k4 = zstep * d0h_prime(Cpol, d0h + 44*k1/45 - 56*k2/15 + 32*k3/9, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+8*zstep/9), 0);
    k5 = zstep * d0h_prime(Cpol, d0h + 19372*k1/6561 - 25360*k2/2187 + 64448*k3/6561 - 212*k4/729, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    k6 = zstep * d0h_prime(Cpol, d0h + 9017*k1/3168 - 355*k2/33 + 46732*k3/5247 + 49*k4/176 - 5103*k5/18656, strain_z, cb, ch, g0);
    strain_z = strain_z0 + (float2)(cz0*(z+zstep), 0);
    d0h_new5 = d0h + 35*k1/384 + 500*k3/1113 + 125*k4/192 - 2187*k5/6784 + 11*k6/84;
    k7 = zstep * d0h_prime(Cpol, d0h_new5, strain_z, cb, ch, g0);
    *rk_error = pytte_rk_error(k1.s0145, k3.s0145, k4.s0145,
                               k5.s0145, k6.s0145, k7.s0145);

    return d0h_new5;
}            

__kernel void estimate_bent_width(const float c1,
                                 const float c2,
                                 const float ir1,
                                 const float phi,
                                 const float t,
                                 const float h,
                                 __global float *beta_const,
                                 __global float *thetaB,
                                 __global float *chcb_mod_global,

                                 __global float *thmin,                                 
                                 __global float *thmax                                
                                 ){

    float dwt, sin_p, cos_p, sin_a0, cos_a0, sin_ah, cos_ah, cot_a0, zstep, deform;
    float sintb, costb;
    unsigned int ii = get_global_id(0);
    
    sin_p = sincos(phi, &cos_p);        
    sin_a0 = sincos(thetaB[ii]+phi, &cos_a0);
    sin_ah = sincos(thetaB[ii]-phi, &cos_ah);
    
    if (sin_a0 == 0) {
        cot_a0 = 0;} 
    else {
        cot_a0 = cos_a0/sin_a0;}     
    
    zstep = t / 1000.;
    
    float4 coeffs = (float4)(c1, c2, ir1, cot_a0);
    float4 scap = (float4)(sin_p*cos_ah, sin_p*sin_ah,
                           cos_p*cos_ah, cos_p*sin_ah);        

    float sin2tb = sin(2*thetaB[ii]);
    sintb = sincos(thetaB[ii], &costb);

    float def_min = 1e16;
    float def_max = -1e16;

    float z = -t;
    for (int j=0; j<10001; j++) {
        deform = h * strain_term(z, t, coeffs, scap);
        if (deform < def_min) {def_min = deform;}
        if (deform > def_max) {def_max = deform;}
        z += zstep;
    }

    float chcb_mod = chcb_mod_global[ii];

    if (sin2tb > sqrt(2*chcb_mod)) {dwt = 2*chcb_mod*h*costb/sin2tb;}
    else {dwt = sqrt(2*chcb_mod)*h*costb;}

    float beta_min = beta_const[ii] - def_max - 2*dwt;
    float beta_max = beta_const[ii] - def_min + 2*dwt;
    
    float sinthmin = sintb + beta_min/h;
    float sinthmax = sintb + beta_max/h;
    
    thmin[ii] = asin(sinthmin)-thetaB[ii];
    if (sinthmax > 1) {thmax[ii]=asin(PI-sinthmin)-thetaB[ii];}
    else {thmax[ii]=asin(sinthmax)-thetaB[ii];}
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void get_amplitudes_pytte(const float c1,
                                   const float c2,
                                   const float ir1,
                                   const float phi,
                                   const float t,
                                   const float tol,
                                   const int stmax,
                                   const int jmax,
                                   const int geometry,
                                   const int td,
                                   __global float *hgh_global,
                                   __global float *hgh_beta_global,
                                   __global float *thetaB,
                                   __global float *alpha0,
                                   __global float *alphah,
                                   __global float2 *c0_global,  
                                   __global float2 *ch_global,
                                   __global float2 *cb_global,
                                   __global float2 *g0_global,
                                   __global float2 *ampS_out,
                                   __global float2 *ampP_out,
                                   __global float *np_glo
                                   ) {

    unsigned int ii = get_global_id(0);
    unsigned int j;
    float sin_a0, cos_a0, cot_a0, sin_p, cos_p, sin_ah, cos_ah, zstep;
    float Cpol = cos(2*thetaB[ii]);

    sin_a0 = sincos(alpha0[ii], &cos_a0);
    sin_ah = sincos(alphah[ii], &cos_ah);
    sin_p = sincos(phi, &cos_p);

    if (sin_a0 == 0) {
        cot_a0 = 0;}
    else {
        cot_a0 = cos_a0/sin_a0;}
    
//    if (geometry==1) {cot_a0=1/cot_a0;};

    float4 scap = (float4)(sin_p*cos_ah, sin_p*sin_ah,
                           cos_p*cos_ah, cos_p*sin_ah);

    float cz1 = scap.s1*c2 - scap.s0*ir1 + scap.s3*c1;
    float cz0 = hgh_global[ii]*(cz1 + ir1*cot_a0*(scap.s1 - scap.s2));
    float cz2 = HALF*t*cz1*0;

    float2 strain_z0 = c0_global[ii] + (float2)(hgh_beta_global[ii] + hgh_global[ii]*cz2, 0);
    float2 strain_z = strain_z0;

//  Fixed step RK4
//    float2 strain_h = (float2)(HALF*zstep*cz0, 0);
//
//    for (j=0; j<jmax; j++) {
//        strain_z = strain_z0 + (float2)(cz0*(double)z, 0);
//        d0h = d0h_next_rk4(zstep, Cpol, d0h, strain_z, strain_h, cb, ch, g0);
//        z = z + zstep;
//    }
//
//    for (j=0; j<jmax; j++) {
////        ksi_z = c0_step+(float2)(hgh_beta_step+hgh*strain_term_z, 0);
//        strain_z = strain_z_z0 + (float2)(cz0*(double)z, 0);
//        ksi = ksi_next_rk4(zstep, Cpol, ksi, strain_z, strain_h, cb, ch);
//        z = z + zstep;
//        }


    float rke = 0;
    float z_correction = 0;
    unsigned int np = 0;
    unsigned int tsteps = 0;

    if (geometry==1) {  // Laue. Moving condition outside of the loop is faster
        zstep = -t / (float)jmax;
        float8 d0h_new;
        float8 d0h = (float8)(0, 0, 1, 0, 0, 0, 1, 0);  // Sigma dhd0, Pi dhd0
        float z = 0;

        while ((z > -t)&&(tsteps<stmax)) {
            tsteps += 1;
            d0h_new = d0h_next_rkdp(z, zstep, cz0, &rke, Cpol, d0h, strain_z0, 
                                    cb_global[ii], ch_global[ii], g0_global[ii]);
            if (rke < tol) {
                d0h = d0h_new;
                pytte_advance_depth(&z, &z_correction, zstep);
                np += 1;
            };
            if (rke > 0) {
                zstep *= min(0.9*sqrt(sqrt(tol/rke)), 4.0);
            } else {
                zstep *= 4.0;
            }    
            zstep = max(zstep, (-t - z) + z_correction);
        }
        mem_fence(CLK_LOCAL_MEM_FENCE);
        if (td==0) { // Diffracted
            ampS_out[ii] = prod_c(d0h.s01, d0h.s23);  // dh sigma
            ampP_out[ii] = prod_c(d0h.s45, d0h.s67);  // dh pi
        } else {  //Transmitted
            ampS_out[ii] = d0h.s23;  // dh sigma
            ampP_out[ii] = d0h.s67;  // dh pi                
        }

    } else {  // Bragg
        zstep = t / (float)jmax;
        float4 ksi_new;
        float4 ksi = (float4)(0, 0, 0, 0);
        float z = -t;
    
        while ((z < 0)&&(tsteps<stmax)) {
            tsteps += 1;
            ksi_new = ksi_next_rkdp(z, zstep, cz0, &rke, Cpol, ksi, strain_z0,
                                    cb_global[ii], ch_global[ii]);
            if (rke < tol) {
                ksi = ksi_new;
                pytte_advance_depth(&z, &z_correction, zstep);
                np += 1;
            };
            if (rke > 0) {
                zstep *= min(0.9*sqrt(sqrt(tol/rke)), 4.0);
            } else {
                zstep *= 4.0;
            }
    
            zstep = min(zstep, -z + z_correction);
    
        }
        mem_fence(CLK_LOCAL_MEM_FENCE);
        ampS_out[ii] = ksi.xy;  // sigma
        ampP_out[ii] = ksi.zw;  // pi
    }

    np_glo[ii] = (float)np;
}

// The host selects precision here, before the compiler expands includes.
typedef float tt_real;
typedef float2 tt_complex;
#include "pytte_reduced.cl"

__kernel void tt_bragg_plain_bent(
                  const int nLayers,
                  __global float2 *Wgrad_global,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
    int arrSize = PRIVATELAYERS;
    __private float2 D0Arr[PRIVATELAYERS+1];
    __private float2 DhArr[PRIVATELAYERS+1];
    float2 C1, C2, C3, C4, Aloc, Bloc, Wloc, Vloc, Wi, Wgrad;
    float8 D0_line, Dh_line, Mvec;
    float2 cOne = (float2)(1.0, 0.0);
    int diff, stripeWidth, stripeHeight;

    unsigned int ii = get_global_id(0);
    int i, j, n, iLayer;
    unsigned int cnt_loc = ii * (nLayers+1);

    Aloc = A[ii]; Bloc = B[ii]; Wloc = W[ii];
    Vloc = V[ii];
    Wgrad = Wgrad_global[ii];
    float2 AB = prod_c(Aloc, Bloc);
    C2 = cOne - Vloc;
    C4 = cOne + Vloc;

    float2 BC2 = prod_c(Bloc, C2);
    float2 BC4 = prod_c(Bloc, C4);

    D0t[cnt_loc] = (float2)(0.0, 0.0);
    Dht[cnt_loc] = (float2)(0.0, 0.0);

    int nStripes = ceil((float)nLayers/(float)arrSize);

    for (n=0; n<nStripes; n++) {
        diff = nLayers - n*arrSize;
        stripeWidth = min(arrSize, diff);
        stripeHeight = n*arrSize;
        for (j=1; j<stripeWidth+1; j++) {
            D0Arr[j] = (float2)(0.0, 0.0);
            DhArr[j] = (float2)(0.0, 0.0);
            }
        //Parallel propagation
        for (i=0; i<stripeHeight; i++) {

            D0Arr[0] = D0t[cnt_loc+i];
            DhArr[0] = Dht[cnt_loc+i];
            for (j=0; j<stripeWidth; j++) {

                iLayer = n*arrSize + i + j + 2;
//                if (ii==0) printf("Parallel: n, i, j, iLayer: %i, %i, %i, %i\n", n, i, j, iLayer);
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad * fabs((float)(iLayer)  - HALF) * HALF;
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);

                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+i] = DhArr[stripeWidth];
            }
        //Triangular propagation
        for (i=0; i<stripeWidth; i++) {

            D0Arr[i] = (float2)(1.0, 0.0);
            DhArr[i] = (float2)(0.0, 0.0);
            for (j=i; j<stripeWidth; j++) {

                iLayer = 2*n*(arrSize) + i + j + 2;
//                if (ii==0) printf("Triangular: n, i, j, iLayer: %i, %i, %i, %i\n", n, i, j, iLayer);
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad * fabs((float)(iLayer)  - HALF) * HALF;
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);

                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+stripeHeight+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+stripeHeight+i] = DhArr[stripeWidth];
            }
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
    Dh[ii] = Dht[cnt_loc+nLayers-1];
    D0[ii] = D0t[cnt_loc+nLayers-1];
}


__kernel void tt_bragg_plain_thickness_bent(
                  const int nLayers,
                  __global float2 *Wgrad_global,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
    int arrSize = PRIVATELAYERS;
    __private float2 D0Arr[PRIVATELAYERS+1];
    __private float2 DhArr[PRIVATELAYERS+1];
    float2 C1, C2, C3, C4, Aloc, Bloc, Wloc, Vloc, Wi, Wgrad;
    float8 D0_line, Dh_line, Mvec;
    float2 cOne = (float2)(1.0, 0.0);
    int diff, stripeWidth, stripeHeight;

    unsigned int ii = get_global_id(0);
    int i, j, n, iLayer;
    unsigned int cnt_loc = ii * (nLayers+1);

    Aloc = A[ii]; Bloc = B[ii]; Wloc = W[ii];
    Vloc = V[ii];
    Wgrad = Wgrad_global[ii];
    float2 AB = prod_c(Aloc, Bloc);
    C2 = cOne - Vloc;
    C4 = cOne + Vloc;

    float2 BC2 = prod_c(Bloc, C2);
    float2 BC4 = prod_c(Bloc, C4);

    D0t[cnt_loc] = (float2)(0.0, 0.0);
    Dht[cnt_loc] = (float2)(0.0, 0.0);

    int nStripes = ceil((float)nLayers/(float)arrSize);

    for (n=0; n<nStripes; n++) {
        diff = nLayers - n*arrSize;
        stripeWidth = min(arrSize, diff);
        stripeHeight = n*arrSize;
        for (j=1; j<stripeWidth+1; j++) {
            D0Arr[j] = (float2)(0.0, 0.0);
            DhArr[j] = (float2)(0.0, 0.0);
            }
        //Parallel propagation
        for (i=0; i<stripeHeight; i++) {

            D0Arr[0] = D0t[cnt_loc+i];
            DhArr[0] = Dht[cnt_loc+i];
            for (j=0; j<stripeWidth; j++) {

                iLayer = n*arrSize + i + j + 2;
//                if (ii==0) printf("Parallel: n, i, j, iLayer: %i, %i, %i, %i\n", n, i, j, iLayer);
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad * fabs((float)(iLayer)  - HALF) * HALF;
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);

                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+i] = DhArr[stripeWidth];
            }
        //Triangular propagation
        for (i=0; i<stripeWidth; i++) {

            D0Arr[i] = (float2)(1.0, 0.0);
            DhArr[i] = (float2)(0.0, 0.0);
            for (j=i; j<stripeWidth; j++) {

                iLayer = 2*n*(arrSize) + i + j + 2;
//                if (ii==0) printf("Triangular: n, i, j, iLayer: %i, %i, %i, %i\n", n, i, j, iLayer);
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad * fabs((float)(iLayer)  - HALF) * HALF;
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);

                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j+1],
                                 DhArr[j+1]);
                D0Arr[j+1] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j+1] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            D0t[cnt_loc+stripeHeight+i] = D0Arr[stripeWidth];
            Dht[cnt_loc+stripeHeight+i] = DhArr[stripeWidth];
            }
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
    Dh[ii] = Dht[cnt_loc+nLayers-1];
    D0[ii] = D0t[cnt_loc+nLayers-1];
}

__kernel void tt_laue_spherical(
                  const int nLayers,
                  const float2 Wgrad,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
    int arrSize = PRIVATELAYERS;
    __private float2 D0Arr[PRIVATELAYERS+1];
    __private float2 DhArr[PRIVATELAYERS+1];
    float2 C1,C2,C3,C4;
    float8 D0_line, Dh_line, Mvec;
    int diff, stripeWidth, stripeHeight;

    unsigned int ii = get_global_id(0);
    int i, j, n;
    unsigned int cnt_loc = ii * (nLayers+1);
    C1 = (float2)(1,0) - W[ii];
    C2 = (float2)(1,0) - V[ii];
    C3 = (float2)(1,0) + W[ii];
    C4 = (float2)(1,0) + V[ii];

    float2 AB = prod_c(A[ii], B[ii]);
    D0_line = (float8)(prod_c(C4, C1),
                        prod_c(A[ii], C1),
                        AB,
                        prod_c(A[ii], C3));
    Dh_line = (float8)(prod_c(B[ii], C4),
                        AB,
                        prod_c(B[ii], C2),
                        prod_c(C3, C2));
    float2 EEr = rec_c(prod_c(C1, C2) - AB);

    D0t[cnt_loc] = (float2)(0.0, 0.0);
    Dht[cnt_loc] = (float2)(0.0, 0.0);

    int nStripes = ceil((float)nLayers/(float)(arrSize-1));

    for (n=0; n<nStripes; n++) {
        diff = nLayers - n*(arrSize-1) + 2;
        stripeWidth = min(arrSize, diff);
        stripeHeight = max(nLayers + 1 - (n+1)*(arrSize-1), 0);

        for (j=0; j<stripeWidth; j++) {
            D0Arr[j] = (float2)(0.0, 0.0);
            DhArr[j] = (float2)(0.0, 0.0);
        }
        //Parallel propagation
        for (i=0; i<stripeHeight; i++) {
            D0Arr[0] = D0t[cnt_loc+i];
            DhArr[0] = Dht[cnt_loc+i];
            for (j=1; j<stripeWidth; j++) {
                if ((n==0)&&(i==0)) {
                    D0Arr[1] = (float2)(1.0, 0.0);
                    DhArr[1] = (float2)(0.0, 0.0);
                } else {
                    Mvec = (float8)(D0Arr[j],
                                     DhArr[j],
                                     D0Arr[j-1],
                                     DhArr[j-1]);
                    D0Arr[j] = prod_c(EEr, dot_c4(D0_line, Mvec));
                    DhArr[j] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            }
            D0t[cnt_loc+i] = D0Arr[stripeWidth-1];
            Dht[cnt_loc+i] = DhArr[stripeWidth-1];
        }
        //Triangular propagation
       for (i=0; i<stripeWidth-1; i++) {
            D0Arr[0] = D0t[cnt_loc+i+stripeHeight];
            DhArr[0] = Dht[cnt_loc+i+stripeHeight];
            for (j=1; j<stripeWidth-i; j++) {
                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j-1],
                                 DhArr[j-1]);
                D0Arr[j] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j] = prod_c(EEr, dot_c4(Dh_line, Mvec));
            }
            D0[ii*(nLayers+1) + (nLayers-stripeHeight) - i] = D0Arr[stripeWidth-i-1];
            Dh[ii*(nLayers+1) + (nLayers-stripeHeight) - i] = DhArr[stripeWidth-i-1];
        }
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
}

__kernel void tt_laue_spherical_bent(
                  const int nLayers,
//                  const float2 Wgrad,
                  __global float2 *Wgrad_global,
                  __global float2 *A,
                  __global float2 *B,
                  __global float2 *W,
                  __global float2 *V,
                  __global float2 *D0t,
                  __global float2 *Dht,
                  __global float2 *D0,
                  __global float2 *Dh
                  )
{
    int arrSize = PRIVATELAYERS;
    __private float2 D0Arr[PRIVATELAYERS+1];
    __private float2 DhArr[PRIVATELAYERS+1];
    float2 C1, C2, C3, C4, Aloc, Bloc, Wloc, Vloc, Wi, Wgrad;
    float8 D0_line, Dh_line, Mvec;
    float2 cOne = (float2)(1.0, 0.0);
    int diff, stripeWidth, stripeHeight;

    unsigned int ii = get_global_id(0);
    int i, j, n, iLayer;
    unsigned int cnt_loc = ii * (nLayers+1);

    Aloc = A[ii]; Bloc = B[ii]; Wloc = W[ii];
    Vloc = V[ii];
    Wgrad = Wgrad_global[ii];
    float2 AB = prod_c(Aloc, Bloc);
    C2 = cOne - Vloc;
    C4 = cOne + Vloc;

    float2 BC2 = prod_c(Bloc, C2);
    float2 BC4 = prod_c(Bloc, C4);

    D0t[cnt_loc] = (float2)(0.0, 0.0);
    Dht[cnt_loc] = (float2)(0.0, 0.0);

    int nStripes = ceil((float)nLayers/(float)(arrSize-1));

    for (n=0; n<nStripes; n++) {
        diff = nLayers - n*(arrSize-1) + 2;
        stripeWidth = min(arrSize, diff);
        stripeHeight = max(nLayers + 1 - (n+1)*(arrSize-1), 0);

        for (j=0; j<stripeWidth; j++) {
            D0Arr[j] = (float2)(0.0, 0.0);
            DhArr[j] = (float2)(0.0, 0.0);
        }
        //Parallel propagation
        for (i=0; i<stripeHeight; i++) {
            D0Arr[0] = D0t[cnt_loc+i];
            DhArr[0] = Dht[cnt_loc+i];
            for (j=1; j<stripeWidth; j++) {
                iLayer = n*(arrSize-1) + i + j - 1;
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad*((float)iLayer - HALF);
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);

                if ((n==0)&&(i==0)) {
                    D0Arr[1] = (float2)(1.0, 0.0);
                    DhArr[1] = (float2)(0.0, 0.0);
                } else {
                    Mvec = (float8)(D0Arr[j],
                                     DhArr[j],
                                     D0Arr[j-1],
                                     DhArr[j-1]);
                    D0Arr[j] = prod_c(EEr, dot_c4(D0_line, Mvec));
                    DhArr[j] = prod_c(EEr, dot_c4(Dh_line, Mvec));
                }
            }
            D0t[cnt_loc+i] = D0Arr[stripeWidth-1];
            Dht[cnt_loc+i] = DhArr[stripeWidth-1];
        }
        //Triangular propagation

       for (i=0; i<stripeWidth-1; i++) {
            D0Arr[0] = D0t[cnt_loc+i+stripeHeight];
            DhArr[0] = Dht[cnt_loc+i+stripeHeight];
            for (j=1; j<stripeWidth-i; j++) {
                iLayer = n*(arrSize-1) + i + j + stripeHeight - 1;
                Wi = (iLayer == 0) ? Wloc : Wloc + Wgrad*((float)iLayer - HALF);
                C1 = cOne - Wi;
                C3 = cOne + Wi;

                D0_line = (float8)(prod_c(C4, C1),
                                    prod_c(Aloc, C1),
                                    AB,
                                    prod_c(Aloc, C3));
                Dh_line = (float8)(BC4,
                                    AB,
                                    BC2,
                                    prod_c(C3, C2));

                float2 EEr = rec_c(prod_c(C1, C2) - AB);
                Mvec = (float8)(D0Arr[j],
                                 DhArr[j],
                                 D0Arr[j-1],
                                 DhArr[j-1]);
                D0Arr[j] = prod_c(EEr, dot_c4(D0_line, Mvec));
                DhArr[j] = prod_c(EEr, dot_c4(Dh_line, Mvec));
            }
            D0[ii*(nLayers+1) + (nLayers-stripeHeight) - i] = D0Arr[stripeWidth-i-1];
            Dh[ii*(nLayers+1) + (nLayers-stripeHeight) - i] = DhArr[stripeWidth-i-1];
        }
    }
    mem_fence(CLK_LOCAL_MEM_FENCE);
}


// Locally periodic reflective gratings. One work-group owns one ray and
// polarization. Matrix entries are distributed over the lanes in the group.
#define GRATING_FENCE (CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

static float2 grating_vacuum_harmonic(
        float y, int order, float4 geometry, int laminar,
        float cotBlaze, float cotAntiblaze)
{
    if (y < 0)
        return cmp0;
    if (y > geometry.z)
        return order == 0 ? cmp1 : cmp0;

    // The vacuum cut lies between the two facets, or inside the groove
    // opening of a laminar profile. geometry = (k, period, depth, valley).
    float left = laminar ? 0 : geometry.w - y*cotAntiblaze;
    float right = laminar ? geometry.w : geometry.w + y*cotBlaze;
    float width = (right-left)/geometry.y;
    if (order == 0)
        return (float2)(width, 0);
    float integral = sinpi(order*width)/(PI*order);
    float angle = -PI*order*(left+right)/geometry.y;
    float cosine;
    float sine = sincos(angle, &cosine);
    return integral*(float2)(cosine, sine);
}

// OpenCL 1.2 has separate address spaces. The choice is uniform across a
// work-group and allows large truncations to use the same pivoted solver.
typedef struct {
    __global float2 *globalData;
    __local float2 *localData;
} GratingLU;

static float2 grating_get(GratingLU a, int index)
{
    return a.localData ? a.localData[index] : a.globalData[index];
}

static void grating_set(GratingLU a, int index, float2 value)
{
    if (a.localData)
        a.localData[index] = value;
    else
        a.globalData[index] = value;
}

static float2 grating_reciprocal(float2 z)
{
    float scale = fmax(fabs(z.x), fabs(z.y));
    float2 unit = z/scale;
    return (conj_c(unit)/abs_c2(unit))/scale;
}

static int grating_lu(
        GratingLU a, __local int *pivots, int n)
{
    int lane = get_local_id(0);
    int groupSize = get_local_size(0);
    for (int k = 0; k < n; ++k) {
        if (lane == 0) {
            int pivot = k;
            float largest = abs_c2(grating_get(a, k*n+k));
            for (int i = k+1; i < n; ++i) {
                float magnitude = abs_c2(grating_get(a, i*n+k));
                if (magnitude > largest) {
                    largest = magnitude;
                    pivot = i;
                }
            }
            // Squaring can overflow or underflow at extreme column scales.
            if (isinf(largest) || largest == 0) {
                largest = 0;
                for (int i = k; i < n; ++i) {
                    float2 z = grating_get(a, i*n+k);
                    float magnitude = hypot(z.x, z.y);
                    if (magnitude > largest) {
                        largest = magnitude;
                        pivot = i;
                    }
                }
            }
            pivots[k] = (largest > 0 && isfinite(largest)) ? pivot : -1;
            if (pivots[k] >= 0)
                grating_set(a, pivot*n+k, grating_reciprocal(grating_get(a, pivot*n+k)));
        }
        barrier(GRATING_FENCE);
        int pivot = pivots[k];
        if (pivot < 0)
            return 0;
        if (pivot != k) {
            for (int j = lane; j < n; j += groupSize) {
                float2 value = grating_get(a, k*n+j);
                grating_set(a, k*n+j, grating_get(a, pivot*n+j));
                grating_set(a, pivot*n+j, value);
            }
        }
        barrier(GRATING_FENCE);
        for (int i = k+1+lane; i < n; i += groupSize)
            grating_set(a, i*n+k, prod_c(grating_get(a, i*n+k), grating_get(a, k*n+k)));
        barrier(GRATING_FENCE);
        int side = n-k-1;
        for (int ij = lane; ij < side*side; ij += groupSize) {
            int i = k+1+ij/side;
            int j = k+1+ij%side;
            grating_set(a, i*n+j, grating_get(a, i*n+j) -
                        prod_c(grating_get(a, i*n+k), grating_get(a, k*n+j)));
        }
        barrier(GRATING_FENCE);
    }
    return 1;
}

static void grating_solve(
        GratingLU lu, __local const int *pivots,
        __global float2 *rhs, int n, int columns)
{
    // Each lane solves one column of the same factored system.
    int groupSize = get_local_size(0);
    for (int col = get_local_id(0); col < columns; col += groupSize) {
        for (int k = 0; k < n; ++k) {
            int pivot = pivots[k];
            float2 value = rhs[k*columns+col];
            rhs[k*columns+col] = rhs[pivot*columns+col];
            rhs[pivot*columns+col] = value;
        }
        for (int i = 1; i < n; ++i) {
            float2 value = rhs[i*columns+col];
            for (int j = 0; j < i; ++j)
                value -= prod_c(grating_get(lu, i*n+j), rhs[j*columns+col]);
            rhs[i*columns+col] = value;
        }
        for (int i = n-1; i >= 0; --i) {
            float2 value = rhs[i*columns+col];
            for (int j = i+1; j < n; ++j)
                value -= prod_c(grating_get(lu, i*n+j), rhs[j*columns+col]);
            rhs[i*columns+col] = prod_c(value, grating_get(lu, i*n+i));
        }
    }
    barrier(GRATING_FENCE);
}

// Solve M^T X = rhs from the same row-pivoted factors of M (no conjugation).
static void grating_solve_transpose(
        GratingLU lu, __local const int *pivots, __global float2 *rhs, int n)
{
    int groupSize = get_local_size(0);
    for (int col = get_local_id(0); col < n; col += groupSize) {
        for (int i = 0; i < n; ++i) {
            float2 value = rhs[i*n+col];
            for (int j = 0; j < i; ++j)
                value -= prod_c(grating_get(lu, j*n+i), rhs[j*n+col]);
            rhs[i*n+col] = prod_c(value, grating_get(lu, i*n+i));
        }
        for (int i = n-1; i >= 0; --i) {
            float2 value = rhs[i*n+col];
            for (int j = i+1; j < n; ++j)
                value -= prod_c(grating_get(lu, j*n+i), rhs[j*n+col]);
            rhs[i*n+col] = value;
        }
        for (int i = n-1; i >= 0; --i) {
            int pivot = pivots[i];
            float2 value = rhs[i*n+col];
            rhs[i*n+col] = rhs[pivot*n+col];
            rhs[pivot*n+col] = value;
        }
    }
    barrier(GRATING_FENCE);
}

typedef struct {
    int n, laminar, polarization, vertical;
    float4 geometry;
    float cThickness, cotBlaze, cotAntiblaze;
    float2 epsSub, epsCoat, invSub, invCoat;
    __global const float *kx;
    __global const float2 *tangentBasis;
    __global const float *weights;
} GratingInputs;

typedef struct {
    __global float2 *state, *trial, *stages, *reflection;
    __global float2 *through;  // selected rows of transmission, transposed
    int throughCount;
    __global float2 *inverse, *epsilon, *a, *b, *op, *ey;
    GratingLU lu;
    __local int *pivots;
    __global float2 *epsHarmonics, *invHarmonics;
    __global float2 *vacuumY, *substrateY, *inverseY;
} GratingWorkspace;

static inline int grating_operator(
        float height, GratingInputs input, GratingWorkspace work, int rkStage)
{
    int lane = get_local_id(0);
    int groupSize = get_local_size(0);
    int n = input.n, polarization = input.polarization, laminar = input.laminar;
    float4 geometry = input.geometry;
    float cThickness = input.cThickness, cotBlaze = input.cotBlaze;
    float cotAntiblaze = input.cotAntiblaze;
    float2 epsSub = input.epsSub, epsCoat = input.epsCoat;
    float2 invSub = input.invSub, invCoat = input.invCoat;
    __global const float *kx = input.kx, *weights = input.weights;
    __global const float2 *tangentBasis = input.tangentBasis;
    __global float2 *epsilon = work.epsilon, *inverse = work.inverse;
    __global float2 *a = work.a, *b = work.b, *op = work.op, *ey = work.ey;
    __global float2 *epsHarmonics = work.epsHarmonics, *invHarmonics = work.invHarmonics;
    GratingLU lu = work.lu;
    __local int *pivots = work.pivots;
    int square = n*n;
    int lastOrder = polarization ? n-1 : n/2;
    for (int order = lane; order <= lastOrder; order += groupSize) {
        float2 v = grating_vacuum_harmonic(height, order, geometry, laminar, cotBlaze, cotAntiblaze);
        float2 vc = cThickness > 0 ? grating_vacuum_harmonic(
            height-cThickness, order, geometry, laminar, cotBlaze, cotAntiblaze) : cmp0;
        epsHarmonics[lastOrder+order] = (order == 0 ? epsSub : cmp0) +
            prod_c(epsCoat-epsSub, v) + prod_c(cmp1-epsCoat, vc);
        if (polarization)
            invHarmonics[lastOrder+order] = (order == 0 ? invSub : cmp0) +
                prod_c(invCoat-invSub, v) + prod_c(cmp1-invCoat, vc);
        if (order) {
            // Only the geometric masks have conjugate symmetry in absorbing media.
            epsHarmonics[lastOrder-order] = prod_c(epsCoat-epsSub, conj_c(v)) +
                                           prod_c(cmp1-epsCoat, conj_c(vc));
            if (polarization)
                invHarmonics[lastOrder-order] = prod_c(invCoat-invSub, conj_c(v)) +
                                               prod_c(cmp1-invCoat, conj_c(vc));
        }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);

    if (!polarization)
        return 1;

    if (rkStage && input.vertical) {
        // H and P are the Fourier matrices of 1/epsilon and epsilon.
        // Retain I-HP for the RHS and factor M = I + sin(blaze)^2 (HP-I).
        float sinSquared = weights[4];
        for (int ij = lane; ij < square; ij += groupSize) {
            int i = ij/n, j = ij%n;
            float2 unit = i == j ? cmp1 : cmp0;
            float2 hp = cmp0;
            for (int m = 0; m < n; ++m)
                hp += prod_c(invHarmonics[i-m+n-1], epsHarmonics[m-j+n-1]);
            a[ij] = unit-hp;
            grating_set(lu, ij, weights[0]*unit + sinSquared*hp);
        }
        barrier(GRATING_FENCE);
        return grating_lu(lu, pivots, n);
    }

    // TM: assemble the Cartesian permittivity of Popov and Neviere,
    // JOSA A 17, 1773 (2000), Eqs. (17)-(20).
    for (int ij = lane; ij < square; ij += groupSize) {
        int i = ij/n;
        int j = ij%n;
        epsilon[ij] = epsHarmonics[i-j+n-1];
        grating_set(lu, ij, invHarmonics[i-j+n-1]);
        inverse[ij] = i == j ? cmp1 : cmp0;
    }
    barrier(GRATING_FENCE);
    if (!grating_lu(lu, pivots, n))
        return 0;
    grating_solve(lu, pivots, inverse, n, n);

    for (int ij = lane; ij < square; ij += groupSize) {
        int i = ij/n;
        int j = ij%n;
        float2 ac = cmp0;
        float2 bc = cmp0;
        if (!laminar) {
            float2 delta = epsilon[ij]-inverse[ij];
            float2 projected = cmp0;
            if (cotAntiblaze != 0)
                for (int m = 0; m < n; ++m)
                    projected += prod_c(epsilon[i*n+m]-inverse[i*n+m],
                                        tangentBasis[m-j+n-1]);
            ac = weights[0]*delta + weights[2]*projected;
            bc = weights[1]*delta + weights[3]*projected;
        }
        a[ij] = inverse[ij] + ac;   // epsilon_xx
        b[ij] = bc;                 // epsilon_xy
        grating_set(lu, ij, epsilon[ij]-ac); // epsilon_yy
        if (!rkStage) {
            ey[ij] = i == j ? (float2)(0, -kx[i]) : cmp0;
            ey[square+ij] = -bc;
        }
    }
    barrier(GRATING_FENCE);
    if (!grating_lu(lu, pivots, n))
        return 0;
    // The blazed TM stages apply the factored system directly to the fields.
    // Only growth estimation and constant laminar layers need all four blocks.
    if (rkStage)
        return 1;
    grating_solve(lu, pivots, ey, n, n);
    if (!laminar)
        grating_solve(lu, pivots, ey+square, n, n);

    for (int ij = lane; ij < square; ij += groupSize) {
        int i = ij/n;
        int j = ij%n;
        float2 hh = cmp0;
        float2 hq = a[ij];
        if (!laminar) {
            for (int m = 0; m < n; ++m) {
                hh += prod_c(b[i*n+m], ey[m*n+j]);
                hq += prod_c(b[i*n+m], ey[square+m*n+j]);
            }
        }
        float2 dx = (float2)(0, kx[i]);
        op[ij] = hh;
        op[square+ij] = hq;
        op[2*square+ij] = prod_c(dx, ey[ij]) - (i == j ? cmp1 : cmp0);
        op[3*square+ij] = laminar ? cmp0 : prod_c(dx, ey[square+ij]);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    return 1;
}

static float grating_growth(
        __global const float2 *op, int n, float k, __local float4 *work)
{
    int lane = get_local_id(0);
    int groupSize = get_local_size(0);
    int square = n*n;
    float4 norms = (float4)(0);
    for (int row = lane; row < n; row += groupSize) {
        float4 rowNorms = (float4)(0);
        for (int col = 0; col < n; ++col) {
            int ij = row*n+col;
            rowNorms += (float4)(abs_c(op[ij]), abs_c(op[square+ij]),
                                abs_c(op[2*square+ij]), abs_c(op[3*square+ij]));
        }
        norms = fmax(norms, rowNorms);
    }
    work[lane] = norms;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int count = groupSize; count > 1; count = (count+1)/2) {
        int offset = (count+1)/2;
        if (lane < count-offset)
            work[lane] = fmax(work[lane], work[lane+offset]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    norms = work[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return k*(fmax(norms.x, norms.w) + sqrt(norms.y*norms.z));
}

static void grating_vertical_slope(
        int n, float k, float sc, float cotBlaze, __global const float *kx,
        __global const float2 *eps, __global const float2 *invEps,
        __global const float2 *oneMinusHP, GratingLU lu, __local int *pivots,
        __global const float2 *trial, __global float2 *ey, __global float2 *slope)
{
    int lane = get_local_id(0), square = n*n;
    int groupSize = get_local_size(0);
    int steep = cotBlaze < 1;
    __global float2 *forward = ey+square;
    // D = i diag(kx). Solve M Ey = sc (I-HP) V - H D U.
    for (int ij = lane; ij < square; ij += groupSize) {
        int row = ij/n, col = ij%n;
        float2 rhs = cmp0, forwardRhs = cmp0;
        for (int m = 0; m < n; ++m) {
            float2 u = trial[m*n+col];
            float2 du = kx[m]*(float2)(-u.y, u.x);
            rhs += sc*prod_c(oneMinusHP[row*n+m], trial[square+m*n+col]) -
                   prod_c(invEps[row-m+n-1], du);
            if (steep) {
                // For Toeplitz P,H, reflecting I-HP across its antidiagonal gives I-PH.
                float2 oneMinusPH = oneMinusHP[(n-1-m)*n+(n-1-row)];
                forwardRhs += prod_c(eps[row-m+n-1], trial[square+m*n+col]) +
                              sc*prod_c(oneMinusPH, du);
            }
        }
        ey[ij] = rhs;
        if (steep)
            forward[(n-1-row)*n+col] = forwardRhs;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    grating_solve(lu, pivots, ey, n, n);
    // For steep faces avoid division by cos(blaze). With J the row reversal,
    // (J M^T J) F = P V + sc (I-PH) D U. Reuse LU for the transposed solve.
    if (steep)
        grating_solve_transpose(lu, pivots, forward, n);
    // U'/k = P (V + tan(blaze) Ey) + tan(blaze) D U; V'/k = D Ey - U.
    for (int ij = lane; ij < square; ij += groupSize) {
        int row = ij/n, col = ij%n;
        float2 u = trial[ij], y = ey[ij];
        float2 first;
        if (steep) {
            first = forward[(n-1-row)*n+col];
        } else {
            float tanBlaze = 1/cotBlaze;
            first = tanBlaze*kx[row]*(float2)(-u.y, u.x);
            for (int m = 0; m < n; ++m)
                first += prod_c(eps[row-m+n-1], trial[square+m*n+col] + tanBlaze*ey[m*n+col]);
        }
        slope[ij] = k*first;
        slope[square+ij] = k*(kx[row]*(float2)(-y.y, y.x) - u);
    }
}


static inline GratingWorkspace grating_workspace(
        __global float2 *workspace, __local float2 *localWork, size_t ray,
        int n, int localLU, int throughCount)
{
    // TE and TM run successively on the same buffers. The TM layout sets
    // the stride. A global LU factor needs one additional matrix per ray.
    int square = n*n;
    int harmonics = 2*n-1;
    size_t stride = (30-localLU)*(size_t)square + 2*harmonics + 3*n + n*throughCount;
    __global float2 *scratch = workspace + ray*stride;

    GratingWorkspace w;
    w.state = scratch;
    w.trial = scratch + 2*square;
    w.stages = scratch + 4*square;
    w.reflection = scratch + 18*square;
    w.inverse = scratch + 19*square;
    w.epsilon = w.inverse + square;
    w.a = w.epsilon + square;
    w.b = w.a + square;
    w.op = w.b + square;
    w.ey = w.op + 4*square;
    w.lu.globalData = w.ey + 2*square;
    w.lu.localData = localLU ? localWork : (__local float2 *)0;
    w.pivots = (__local int *)(localWork + (localLU ? square : 0));
    w.epsHarmonics = scratch + (30-localLU)*square;
    w.invHarmonics = w.epsHarmonics + harmonics;
    w.vacuumY = w.epsHarmonics + 2*harmonics;
    w.substrateY = w.vacuumY + n;
    w.inverseY = w.substrateY + n;
    w.through = w.inverseY + n;
    w.throughCount = throughCount;
    return w;
}

static inline void grating_initialize(
        GratingInputs input, GratingWorkspace work,
        __global const float2 *beta, __global const float2 *betaSub,
        int finiteBase, __global const int *orders)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    int n = input.n;
    float k = input.geometry.x;
    for (int i = lane; i < n; i += groupSize) {
        float2 vac = beta[i]/k, sub = betaSub[i]/k;
        if (finiteBase)
            sub = betaSub[(1+input.polarization)*n+i];
        else if (input.polarization)
            sub = div_c(sub, input.epsSub);
        work.vacuumY[i] = (float2)(-vac.y, vac.x);
        work.substrateY[i] = (float2)(-sub.y, sub.x);
        work.inverseY[i] = grating_reciprocal(work.vacuumY[i]);
    }
    for (int j = lane; j < n*n; j += groupSize)
        work.reflection[j] = cmp0;
    for (int j = lane; j < n*work.throughCount; j += groupSize)
        work.through[j] = j/work.throughCount == orders[j%work.throughCount] ? cmp1 : cmp0;
    barrier(CLK_GLOBAL_MEM_FENCE);
}

static inline float grating_minimum_growth(
        int n, int polarization, __global const float2 *beta,
        __global const float2 *betaSub, __local float *errorSums)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    float maxBeta = 0;
    for (int i = lane; i < n; i += groupSize) {
        maxBeta = fmax(maxBeta, abs_c(beta[i]));
        if (polarization)
            maxBeta = fmax(maxBeta, abs_c(betaSub[i]));
    }
    errorSums[lane] = maxBeta;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int count = groupSize; count > 1; count = (count+1)/2) {
        int offset = (count+1)/2;
        if (lane < count-offset)
            errorSums[lane] = fmax(errorSums[lane], errorSums[lane+offset]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float minimumGrowth = errorSums[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    return minimumGrowth;
}

static inline int grating_region_growth(
        GratingInputs input, GratingWorkspace work, float lower, float upper,
        __local float4 *norms, float *rate)
{
    int samples = input.laminar ? 1 : (input.polarization ? 3 : 0);
    for (int sample = 0; sample < samples; ++sample) {
        float fraction = input.laminar ? (float)0.5 : (float)0.25*(1+sample);
        float height = lower + fraction*(upper-lower);
        if (!grating_operator(height, input, work, 0))
            return 0;
        if (input.polarization)
            *rate = fmax(*rate, grating_growth(work.op, input.n, input.geometry.x, norms));
    }
    return 1;
}

static inline void grating_start_interval(int n, GratingWorkspace work, int first)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    int square = n*n;
    for (int ij = lane; ij < square; ij += groupSize) {
        int i = ij/n;
        float2 unit = i == ij%n ? cmp1 : cmp0;
        work.state[ij] = unit + work.reflection[ij];
        work.state[square+ij] = prod_c(first ? work.substrateY[i] : work.vacuumY[i],
                                       work.reflection[ij]-unit);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
}

static inline void grating_swap_states(GratingWorkspace *work)
{
    __global float2 *saved = work->state;
    work->state = work->trial;
    work->trial = saved;
}

// Each work-item accumulates two adjacent trial columns. Share each
// operator coefficient between the two products and handle the odd tail.
static inline void grating_te_slope(
        GratingInputs input, GratingWorkspace work, __global float2 *slope)
{
    int n = input.n, square = n*n, pairs = (n+1)/2;
    float k = input.geometry.x;
    __global const float2 *trial = work.trial, *coeff = work.epsHarmonics;
    for (int pair = get_local_id(0); pair < n*pairs; pair += get_local_size(0)) {
        int row = pair/pairs, col = 2*(pair%pairs), ij = row*n+col;
        float2 diagonal = (float2)(input.kx[row]*input.kx[row], 0) - coeff[n/2];
        float2 left = prod_c(diagonal, trial[ij]);
        float2 right = col+1 < n ? prod_c(diagonal, trial[ij+1]) : cmp0;
        for (int m = max(0, row-n/2); m <= min(n-1, row+n/2); ++m) {
            if (m == row)
                continue;
            float2 value = coeff[row-m+n/2];
            left -= prod_c(value, trial[m*n+col]);
            if (col+1 < n)
                right -= prod_c(value, trial[m*n+col+1]);
        }
        slope[ij] = k*trial[square+ij];
        slope[square+ij] = k*left;
        if (col+1 < n) {
            slope[ij+1] = k*trial[square+ij+1];
            slope[square+ij+1] = k*right;
        }
    }
}

// Return two neighboring elements of a matrix product. The last pair
// has one valid column when the Fourier basis has odd size.
static inline float4 grating_product_pair(
        __global const float2 *row, __global const float2 *matrix, int n, int col)
{
    float2 left = cmp0, right = cmp0;
    for (int m = 0; m < n; ++m) {
        float2 coefficient = row[m];
        left += prod_c(coefficient, matrix[m*n+col]);
        if (col+1 < n)
            right += prod_c(coefficient, matrix[m*n+col+1]);
    }
    return (float4)(left, right);
}

static inline void grating_laminar_tm_slope(
        GratingInputs input, GratingWorkspace work, __global float2 *slope)
{
    int n = input.n, square = n*n, pairs = (n+1)/2;
    __global const float2 *trial = work.trial, *op = work.op;
    for (int pair = get_local_id(0); pair < n*pairs; pair += get_local_size(0)) {
        int row = pair/pairs, col = 2*(pair%pairs), ij = row*n+col;
        float4 du = grating_product_pair(op+square+row*n, trial+square, n, col);
        float4 dv = grating_product_pair(op+2*square+row*n, trial, n, col);
        slope[ij] = input.geometry.x*du.xy;
        slope[square+ij] = input.geometry.x*dv.xy;
        if (col+1 < n) {
            slope[ij+1] = input.geometry.x*du.zw;
            slope[square+ij+1] = input.geometry.x*dv.zw;
        }
    }
}

// D = i diag(kx). Solve epsilon_yy Ey = -D U - B V for the current trials.
// The two rows of the derivative are k (A V + B Ey) and k (D Ey - U).
static inline void grating_blazed_tm_slope(
        GratingInputs input, GratingWorkspace work, __global float2 *slope)
{
    int n = input.n, square = n*n;
    int lane = get_local_id(0), groupSize = get_local_size(0);
    __global const float2 *trial = work.trial;
    __global float2 *ey = work.ey;
    for (int ij = lane; ij < square; ij += groupSize) {
        int row = ij/n, col = ij%n;
        float2 u = trial[ij];
        float2 rhs = input.kx[row]*(float2)(u.y, -u.x);
        float2 av = cmp0;
        for (int m = 0; m < n; ++m) {
            float2 v = trial[square+m*n+col];
            rhs -= prod_c(work.b[row*n+m], v);
            av += prod_c(work.a[row*n+m], v);
        }
        ey[ij] = rhs;
        slope[ij] = av;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    grating_solve(work.lu, work.pivots, ey, n, n);
    int pairs = (n+1)/2;
    for (int pair = lane; pair < n*pairs; pair += groupSize) {
        int row = pair/pairs, col = 2*(pair%pairs), ij = row*n+col;
        float4 by = grating_product_pair(work.b+row*n, ey, n, col);
        float2 y = ey[ij];
        float2 dv = input.kx[row]*(float2)(-y.y, y.x) - trial[ij];
        slope[ij] = input.geometry.x*(slope[ij] + by.xy);
        slope[square+ij] = input.geometry.x*dv;
        if (col+1 < n) {
            y = ey[ij+1];
            dv = input.kx[row]*(float2)(-y.y, y.x) - trial[ij+1];
            slope[ij+1] = input.geometry.x*(slope[ij+1] + by.zw);
            slope[square+ij+1] = input.geometry.x*dv;
        }
    }
}

// Return the mean squared RK error, or -1 when operator factorization fails.
static inline float grating_rk_step(
        GratingInputs input, GratingWorkspace work, float y, float h,
        float insideBottom, float insideTop, float tolerance, int haveFirstSlope,
        int swapSlopes, __local float *errorSums)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    int n = input.n, square = n*n, stateSize = 2*square;
    __global float2 *state = work.state, *trial = work.trial;
    __global float2 *slopes[7];
    for (int s = 0; s < 7; ++s)
        slopes[s] = work.stages + s*stateSize;
    if (swapSlopes) {
        slopes[0] = work.stages + 6*stateSize;
        slopes[6] = work.stages;
    }

    for (int stage = haveFirstSlope; stage < 7; ++stage) {
        for (int ij = lane; ij < stateSize; ij += groupSize) {
            float2 sum = cmp0;
            for (int previous = 0; previous < stage; ++previous)
                sum += cy_dp[stage-1][previous]*slopes[previous][ij];
            trial[ij] = state[ij] + h*sum;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        // The two endpoint stages use different fields at the same height.
        if (!input.laminar && stage != 6) {
            float height = y + (stage == 0 ? 0 : cx_dp[stage-1]*h);
            if (!grating_operator(clamp(height, insideBottom, insideTop), input, work, 1))
                return -1;
        }
        __global float2 *slope = slopes[stage];
        if (!input.polarization)
            grating_te_slope(input, work, slope);
        else if (input.laminar)
            grating_laminar_tm_slope(input, work, slope);
        else if (input.vertical)
            grating_vertical_slope(n, input.geometry.x, input.weights[1], input.cotBlaze,
                input.kx, work.epsHarmonics, work.invHarmonics, work.a, work.lu,
                work.pivots, trial, work.ey, slope);
        else
            grating_blazed_tm_slope(input, work, slope);
        barrier(CLK_GLOBAL_MEM_FENCE);
    }

    float errorSum = 0;
    for (int ij = lane; ij < stateSize; ij += groupSize) {
        float2 error = cmp0;
        for (int s = 0; s < 7; ++s)
            error += (c_out_dp[s]-c_out_dp4[s])*slopes[s][ij];
        float2 old = state[ij], next = trial[ij];
        float max2 = fmax(abs_c2(old), abs_c2(next));
        float magnitude = isinf(max2) ?
            fmax(hypot(old.x, old.y), hypot(next.x, next.y)) : sqrt(max2);
        float scale = tolerance*(1+magnitude);
        float2 relative = (h*error)/scale;
        if (!all(isfinite(relative)))
            relative = (error/scale)*h;
        float squared = abs_c2(relative);
        errorSum += isfinite(squared) && isfinite(scale) &&
            all(isfinite(old)) && all(isfinite(next)) ? squared : INFINITY;
    }
    errorSums[lane] = errorSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int count = groupSize; count > 1; count = (count+1)/2) {
        int offset = (count+1)/2;
        if (lane < count-offset)
            errorSums[lane] += errorSums[lane+offset];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float meanSquared = errorSums[0]/stateSize;
    barrier(CLK_LOCAL_MEM_FENCE);
    return meanSquared;
}

static inline int grating_match_boundary(int n, GratingWorkspace work)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    int square = n*n;
    __global float2 *state = work.state, *inverseY = work.inverseY;
    __global float2 *inverse = work.stages + square, *reflection = work.reflection;
    GratingLU lu = work.lu;
    __local int *pivots = work.pivots;
    // Project onto downward and upward waves. Solve S*down = up
    // by transposing the arrays for the left-sided LU solver.
    for (int ij = lane; ij < square; ij += groupSize) {
        int i = ij/n;
        int transpose = (ij%n)*n+i;
        float2 normal = prod_c(state[square+ij], inverseY[i]);
        grating_set(lu, transpose, (state[ij]-normal)/2);
        inverse[transpose] = (state[ij]+normal)/2;
    }
    barrier(GRATING_FENCE);
    if (!grating_lu(lu, pivots, n)) {
        return 0;
    }
    grating_solve(lu, pivots, inverse, n, n);
    // T_new = T_old inv(down). Reuse the factors of down transposed.
    if (work.throughCount)
        grating_solve(lu, pivots, work.through, n, work.throughCount);
    for (int ij = lane; ij < square; ij += groupSize)
        reflection[ij] = inverse[(ij%n)*n+ij/n];
    barrier(CLK_GLOBAL_MEM_FENCE);
    return 1;
}

// At the crest we only need S e_0. Solve down x = e_0, then evaluate
// up x at the requested orders. Earlier boundaries require all of S.
static inline int grating_final_match(
        int n, GratingWorkspace work, int orderCount,
        __global const int *orders, __global float2 *output)
{
    int lane = get_local_id(0), groupSize = get_local_size(0);
    int square = n*n;
    __global float2 *solution = work.stages;
    __global float2 *up = work.stages + n;
    for (int ij = lane; ij < square; ij += groupSize) {
        int row = ij/n;
        float2 normal = prod_c(work.state[square+ij], work.inverseY[row]);
        grating_set(work.lu, ij, (work.state[ij]-normal)/2);
        up[ij] = (work.state[ij]+normal)/2;
    }
    for (int i = lane; i < n; i += groupSize)
        solution[i] = i == n/2 ? cmp1 : cmp0;
    barrier(GRATING_FENCE);
    if (!grating_lu(work.lu, work.pivots, n))
        return 1;
    grating_solve(work.lu, work.pivots, solution, n, 1);
    for (int j = lane; j < orderCount; j += groupSize) {
        int row = orders[j];
        float2 field = cmp0;
        for (int m = 0; m < n; ++m) {
            float2 coefficient = work.throughCount ?
                work.through[m*orderCount+j] : up[row*n+m];
            field += prod_c(coefficient, solution[m]);
        }
        output[j] = field;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    return 0;
}

static inline int grating_integrate(
        GratingInputs input, GratingWorkspace *workspace,
        float bottom, float top, float tolerance, __local float *errorSums)
{
    GratingWorkspace work = *workspace;
    float insideBottom = nextafter(bottom, top);
    float insideTop = nextafter(top, bottom);
    if (insideTop < insideBottom)
        insideBottom = insideTop = bottom;

    float y = bottom, h = (top-bottom)/4;
    int attempts = 0, haveFirstSlope = 0, swapSlopes = 0;
    while (y < top) {
        h = fmin(h, top-y);
        if (++attempts > 10000 || y+h <= y)
            return 2;
        float meanSquared = grating_rk_step(
            input, work, y, h, insideBottom, insideTop, tolerance, haveFirstSlope,
            swapSlopes, errorSums);
        if (meanSquared < 0)
            return 1;
        if (meanSquared <= 1) {
            grating_swap_states(&work);
            swapSlopes = !swapSlopes;
            y = h == top-y ? top : y+h;
        }
        // A rejected attempt leaves its first slope valid.
        haveFirstSlope = 1;
        h *= meanSquared == 0 ? (float)5 : clamp(
            (float)0.9*pow(meanSquared, (float)-0.1), (float)0.2, (float)5);
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    *workspace = work;
    return 0;
}

// Integrate unit downward and upward waves for one short laminar interval.
// The four assembly buffers from inverse through b are free once the
// constant operator is built. Reuse them for the two block columns of T.
static inline int grating_laminar_transfer(
        GratingInputs input, GratingWorkspace work, float thickness,
        float tolerance, __local float *errorSums)
{
    int n = input.n, square = n*n;
    int lane = get_local_id(0), groupSize = get_local_size(0);
    __global float2 *transfer = work.inverse;
    for (int block = 0; block < 2; ++block) {
        for (int ij = lane; ij < square; ij += groupSize) {
            int diagonal = ij/n == ij%n;
            float2 normal = diagonal ? work.vacuumY[ij%n] : cmp0;
            work.state[ij] = diagonal ? cmp1 : cmp0;
            work.state[square+ij] = block == 0 ? -normal : normal;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        int error = grating_integrate(input, &work, 0, thickness, tolerance, errorSums);
        if (error)
            return error;
        for (int j = lane; j < 2*square; j += groupSize)
            transfer[block*2*square+j] = work.state[j];
        barrier(CLK_GLOBAL_MEM_FENCE);
    }

    return 0;
}

static inline void grating_apply_transfer(int n, GratingWorkspace work)
{
    int square = n*n;
    __global const float2 *transfer = work.inverse;
    // At each interval entrance the down-going wave is I and the
    // up-going wave is S. Apply both field blocks to each column of S.
    for (int ij = get_local_id(0); ij < square; ij += get_local_size(0)) {
        int row = ij/n, col = ij%n;
        float2 u = transfer[ij], v = transfer[square+ij];
        for (int m = 0; m < n; ++m) {
            float2 r = work.reflection[m*n+col];
            u += prod_c(transfer[2*square+row*n+m], r);
            v += prod_c(transfer[3*square+row*n+m], r);
        }
        work.state[ij] = u;
        work.state[square+ij] = v;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
}

static inline int grating_propagate(
        GratingInputs input, GratingWorkspace work, float tolerance,
        __global const float2 *beta, __global const float2 *betaSub,
        int finiteBase, int orderCount, __global const int *orders, __global float2 *output,
        __local float4 *norms, __local float *errorSums)
{
    int n = input.n;
    grating_initialize(input, work, beta, betaSub, finiteBase, orders);
    float minimumGrowth = grating_minimum_growth(n, input.polarization, beta, betaSub, errorSums);
    float depth = input.geometry.z, coat = input.cThickness;
    float boundaries[4] = {0, fmin(depth, coat), fmax(depth, coat), depth+coat};

    int first = 1;
    for (int region = 0; region < 3; ++region) {
        float lower = boundaries[region], upper = boundaries[region+1];
        if (upper <= lower)
            continue;
        float growth = minimumGrowth;
        if (!grating_region_growth(input, work, lower, upper, norms, &growth))
            return 1;
        float sections = ceil((upper-lower)*growth/3);
        if (!isfinite(sections) || sections >= (float)2147483648.0)
            return 2;
        int count = max(1, (int)sections);
        // The first interval has the substrate admittance. Reuse a vacuum
        // transfer when it replaces more than two integrations in this region.
        int startReuse = first;
        int reuse = input.laminar && count-startReuse > 2;
        for (int interval = 0; interval < count; ++interval) {
            float bottom = lower + (upper-lower)*((float)interval/count);
            float top = interval == count-1 ? upper :
                lower + (upper-lower)*((float)(interval+1)/count);
            if (top <= bottom)
                continue;

            if (reuse && interval >= startReuse) {
                if (interval == startReuse) {
                    int error = grating_laminar_transfer(
                        input, work, (upper-lower)/count, tolerance, errorSums);
                    if (error)
                        return error;
                }
                grating_apply_transfer(n, work);
            } else {
                grating_start_interval(n, work, first);
                int error = grating_integrate(input, &work, bottom, top, tolerance, errorSums);
                if (error)
                    return error;
            }

            if (top == boundaries[3])
                return grating_final_match(n, work, orderCount, orders, output);
            if (!grating_match_boundary(n, work))
                return 1;
            first = 0;
        }
    }
    return 2;
}

static inline void grating_amplitude(
        int laminar, int polarization, int vertical, int n, int orderCount,
        float cThickness, float cotBlaze, float cotAntiblaze, float tolerance,
        int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry,
        __global const float *kx, __global const float2 *beta,
        __global const float2 *betaSub, __global const int *orders,
        __global const float2 *permittivities, __global const float2 *tangentBasis,
        __global const float *weights, __global float2 *reflected,
        __global int *status, __global float2 *workspace,
        __local float2 *localWork, __local float4 *norms)
{
    size_t ray = get_group_id(0);
    size_t result = 2*ray + polarization;
    __global const float2 *eps = permittivities + (sharedMaterial ? 0 : 4*ray);
    GratingInputs input = {n, laminar, polarization, vertical, geometry[ray],
                           cThickness, cotBlaze, cotAntiblaze, eps[0], eps[1],
                           eps[2], eps[3], kx + ray*n, tangentBasis, weights};
    GratingWorkspace work = grating_workspace(workspace, localWork, ray, n, localLU,
                                              transmit ? orderCount : 0);
    __global float2 *output = reflected + result*orderCount;
    __local float *errorSums = (__local float *)(norms + get_local_size(0));
    int error = grating_propagate(input, work, tolerance, beta + ray*n,
                                  betaSub + ray*n*(finiteBase ? 3 : 1),
                                  finiteBase, orderCount, orders + ray*orderCount,
                                  output, norms, errorSums);
    if (get_local_id(0) == 0) {
        if (!error) {
            for (int j = 0; j < orderCount; ++j)
                if (!all(isfinite(output[j])))
                    error = 4;
        }
        status[result] = error;
    }
}

__kernel void get_amplitude_grating_laminar_te(
        int n, int orderCount, float cThickness, float cotBlaze, float cotAntiblaze,
        float tolerance, int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry, __global const float *kx,
        __global const float2 *beta, __global const float2 *betaSub,
        __global const int *orders, __global const float2 *permittivities,
        __global const float2 *tangentBasis, __global const float *weights,
        __global float2 *reflected, __global int *status,
        __global float2 *workspace, __local float2 *localWork, __local float4 *norms)
{
    grating_amplitude(1, 0, 0, n, orderCount, cThickness, cotBlaze, cotAntiblaze,
                      tolerance, sharedMaterial, finiteBase, transmit, localLU,
                      geometry, kx, beta, betaSub,
                      orders, permittivities, tangentBasis, weights, reflected, status,
                      workspace, localWork, norms);
}

__kernel void get_amplitude_grating_laminar_tm(
        int n, int orderCount, float cThickness, float cotBlaze, float cotAntiblaze,
        float tolerance, int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry, __global const float *kx,
        __global const float2 *beta, __global const float2 *betaSub,
        __global const int *orders, __global const float2 *permittivities,
        __global const float2 *tangentBasis, __global const float *weights,
        __global float2 *reflected, __global int *status,
        __global float2 *workspace, __local float2 *localWork, __local float4 *norms)
{
    grating_amplitude(1, 1, 0, n, orderCount, cThickness, cotBlaze, cotAntiblaze,
                      tolerance, sharedMaterial, finiteBase, transmit, localLU,
                      geometry, kx, beta, betaSub,
                      orders, permittivities, tangentBasis, weights, reflected, status,
                      workspace, localWork, norms);
}

__kernel void get_amplitude_grating_blazed_te(
        int n, int orderCount, float cThickness, float cotBlaze, float cotAntiblaze,
        float tolerance, int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry, __global const float *kx,
        __global const float2 *beta, __global const float2 *betaSub,
        __global const int *orders, __global const float2 *permittivities,
        __global const float2 *tangentBasis, __global const float *weights,
        __global float2 *reflected, __global int *status,
        __global float2 *workspace, __local float2 *localWork, __local float4 *norms)
{
    grating_amplitude(0, 0, 0, n, orderCount, cThickness, cotBlaze, cotAntiblaze,
                      tolerance, sharedMaterial, finiteBase, transmit, localLU,
                      geometry, kx, beta, betaSub,
                      orders, permittivities, tangentBasis, weights, reflected, status,
                      workspace, localWork, norms);
}

__kernel void get_amplitude_grating_blazed_tm(
        int n, int orderCount, float cThickness, float cotBlaze, float cotAntiblaze,
        float tolerance, int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry, __global const float *kx,
        __global const float2 *beta, __global const float2 *betaSub,
        __global const int *orders, __global const float2 *permittivities,
        __global const float2 *tangentBasis, __global const float *weights,
        __global float2 *reflected, __global int *status,
        __global float2 *workspace, __local float2 *localWork, __local float4 *norms)
{
    grating_amplitude(0, 1, 0, n, orderCount, cThickness, cotBlaze, cotAntiblaze,
                      tolerance, sharedMaterial, finiteBase, transmit, localLU,
                      geometry, kx, beta, betaSub,
                      orders, permittivities, tangentBasis, weights, reflected, status,
                      workspace, localWork, norms);
}

__kernel void get_amplitude_grating_vertical_tm(
        int n, int orderCount, float cThickness, float cotBlaze, float cotAntiblaze,
        float tolerance, int sharedMaterial, int finiteBase, int transmit, int localLU,
        __global const float4 *geometry, __global const float *kx,
        __global const float2 *beta, __global const float2 *betaSub,
        __global const int *orders, __global const float2 *permittivities,
        __global const float2 *tangentBasis, __global const float *weights,
        __global float2 *reflected, __global int *status,
        __global float2 *workspace, __local float2 *localWork, __local float4 *norms)
{
    grating_amplitude(0, 1, 1, n, orderCount, cThickness, cotBlaze, cotAntiblaze,
                      tolerance, sharedMaterial, finiteBase, transmit, localLU,
                      geometry, kx, beta, betaSub,
                      orders, permittivities, tangentBasis, weights, reflected, status,
                      workspace, localWork, norms);
}

// XRT_CL selects precision in this translation unit before expanding includes.
typedef float reduced_real;
typedef float2 reduced_complex;

// Specialize shared routines for each polarization and Fourier basis.
// Other OpenCL compilers use plain inline.
#ifdef __has_attribute
#if __has_attribute(always_inline)
#define REDUCED_INLINE static inline __attribute__((always_inline))
#endif
#endif
#ifndef REDUCED_INLINE
#define REDUCED_INLINE static inline
#endif

#include "grating_reduced.cl"
#include "grating_layers.cl"
#include "grating_multilayer.cl"
#include "grating_blazed.cl"
#undef REDUCED_INLINE
