/*
 * MIT License
 *
 * Copyright (c) 2024 CSCS, ETH Zurich, University of Basel, University of Zurich
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*! @file artificial resistivity kernels
 *
 * @author Nicolas Mueller
 */

#pragma once

#include <cmath>
#include <tuple>
#include <utility>

#include "cstone/cuda/annotation.hpp"
#include "cstone/primitives/math.hpp"
#include "cstone/primitives/stl.hpp"
#include "cstone/util/tuple.hpp"

namespace sph::magneto
{

namespace detail
{
template<std::size_t Offset, class Tuple, std::size_t... Is>
inline constexpr auto tupleSelect(const Tuple& t, std::index_sequence<Is...>)
{
    return std::make_tuple(std::get<Offset + Is>(t)...);
}
} // namespace detail

/*! @brief first @p N elements of @p t
 *
 * The ijLoop input tuple is shared between the interaction and the postamble, so a compile-time optional field
 * block can only be appended at the end. tupleHead and tupleTail give each consumer the slice it needs.
 */
template<std::size_t N, class Tuple>
inline constexpr auto tupleHead(const Tuple& t)
{
    return detail::tupleSelect<0>(t, std::make_index_sequence<N>{});
}

//! @brief elements [Offset, tuple_size) of @p t
template<std::size_t Offset, class Tuple>
inline constexpr auto tupleTail(const Tuple& t)
{
    return detail::tupleSelect<Offset>(t, std::make_index_sequence<std::tuple_size_v<Tuple> - Offset>{});
}

//! @brief 3x3 matrix-vector product where the matrix is given as its three rows; result type follows @p vec
template<class Tv, class Tm>
HOST_DEVICE_FUN inline cstone::Vec3<Tv> matvec3(const cstone::Vec3<Tm>& row_x, const cstone::Vec3<Tm>& row_y,
                                                const cstone::Vec3<Tm>& row_z, const cstone::Vec3<Tv>& vec)
{
    cstone::Vec3<Tv> ret;
    ret[0] = row_x[0] * vec[0] + row_x[1] * vec[1] + row_x[2] * vec[2];
    ret[1] = row_y[0] * vec[0] + row_y[1] * vec[1] + row_y[2] * vec[2];
    ret[2] = row_z[0] * vec[0] + row_z[1] * vec[1] + row_z[2] * vec[2];
    return ret;
}

/*! @brief slope-limited reconstruction correction for the B-field difference B_ab = B_a - B_b
 *
 * Mirrors the velocity-side SLR scheme of García-Senz & Cabezón (2026). See PR Slr#597
 *
 * @param R           relative position vector (x_a - x_b)
 * @param eta_ab      min(|R|/h_a, |R|/h_b)  (q_ab in the paper, Eq. 15)
 * @param eta_crit    cbrt(32π / (3 n_b))    (q_crit, Eq. 16)
 * @param balsi       Balsara-like factor (1-B_a^p) for particle a (use 1 to disable)
 * @param balsj       Balsara-like factor (1-B_b^p) for particle b
 * @param gradBx_a    ∇Bx at particle a (∂Bx/∂x, ∂Bx/∂y, ∂Bx/∂z); same for By, Bz and particle b
 * @return            additive correction Δ such that B_ab_SLR = B_ab + Δ
 */
template<class Tc, class T>
HOST_DEVICE_FUN inline cstone::Vec3<Tc>
mhdSLRCorrection(cstone::Vec3<Tc> R, Tc eta_ab, T eta_crit, T balsi, T balsj, cstone::Vec3<T> gradBx_a,
                 cstone::Vec3<T> gradBy_a, cstone::Vec3<T> gradBz_a, cstone::Vec3<T> gradBx_b,
                 cstone::Vec3<T> gradBy_b, cstone::Vec3<T> gradBz_b)
{
    constexpr T q_fold_inv = 5.0f; // 1/q_fold with q_fold = 0.2 (Frontiere et al. 2017)
    
    cstone::Vec3<Tc> JBR_a = matvec3(gradBx_a, gradBy_a, gradBz_a, R);
    cstone::Vec3<Tc> JBR_b = matvec3(gradBx_b, gradBy_b, gradBz_b, R);

    // R · J_B · R
    T RJBR_a = T(dot(R, JBR_a));
    T RJBR_b = T(dot(R, JBR_b));

    // κ_ab (Eq. 14)
    T kappa_ab = T(1);
    if (eta_ab < eta_crit) // force limiter to zero for anomalously close particle pairs
    {
        T etaDiff = T(q_fold_inv) * T(eta_ab - eta_crit);
        kappa_ab  = std::exp(-etaDiff * etaDiff);
    }

    T F_ab   = (RJBR_b != T(0)) ? RJBR_a / RJBR_b : T(0); // Eq. 17
    T F_abp1 = T(1) + F_ab;

    // van Leer-like limiter (Eq. 13), with the 0.5 from Eqs. 11-12 absorbed into phi_ab
    T limiter = T(4) * F_ab / (F_abp1 * F_abp1);
    T vanLeer = (limiter < T(0)) ? T(0) : (limiter > T(1) ? T(1) : limiter);
    T phi_ab  = T(0.5) * kappa_ab * vanLeer;

    return Tc(-phi_ab) * (Tc(balsi) * JBR_a + Tc(balsj) * JBR_b);
}

/*! @brief minmod limiter in the form that multiplies the average of the two slopes (ChaNGa SlopeLimiter.h)
 *
 * The classical minmod phi_c(A) = min(1, A) is converted by phi(A) = 2 phi_c(A) / (1 + A), which restores the
 * a <-> b invariance phi(A) = phi(1/A). phi(1) = 1, phi = 0 for A <= 0. Always <= the van Leer form 4A/(1+A)^2.
 */
template<class T>
HOST_DEVICE_FUN inline T minmodAvg(T A)
{
    return (A > T(0)) ? stl::min(T(1), T(2) * stl::min(T(1), A) / (T(1) + A)) : T(0);
}

/*! @brief ChaNGa-style (SLRC) reconstructed B-field difference B'_ab
 *
 * Port of ChaNGa's reconstructDiffComponentwise() + limitOvershoot() (SlopeLimiter.h), default limiter (minmod).
 * Differences to mhdSLRCorrection:
 *   - one limiter per component of B, from the ratio of that component's two one-sided slopes along R
 *   - minmod instead of van Leer
 *   - per-component overshoot guard: a sign flip w.r.t. the raw difference is reflected (not zeroed) and the
 *     magnitude is clamped to |B_ab,k|. This guarantees B_ab . B'_ab >= 0, i.e. non-negative resistive heating
 *   - no close-pair guard kappa_ab
 *
 * @param R      relative position vector (x_a - x_b)
 * @param B_ab   raw difference B_a - B_b
 * @param balsi, balsj  modulation weights on the slopes in the average (1: off), the limiter sees unweighted slopes
 * @param gradBx_a ... gradBz_b  rows of the B Jacobian at particles a and b
 * @return       reconstructed difference B'_ab (not an additive correction)
 */
template<class Tc, class T>
HOST_DEVICE_FUN inline cstone::Vec3<Tc>
mhdSLRCReconstruct(cstone::Vec3<Tc> R, cstone::Vec3<Tc> B_ab, T balsi, T balsj, cstone::Vec3<T> gradBx_a,
                   cstone::Vec3<T> gradBy_a, cstone::Vec3<T> gradBz_a, cstone::Vec3<T> gradBx_b,
                   cstone::Vec3<T> gradBy_b, cstone::Vec3<T> gradBz_b)
{
    // sqrt(FLT_MIN), ChaNGa's reconEps(): zero-slope guard on the denominator
    constexpr T eps = T(1.0842021724855044e-19);

    cstone::Vec3<Tc> JBR_a = matvec3(gradBx_a, gradBy_a, gradBz_a, R);
    cstone::Vec3<Tc> JBR_b = matvec3(gradBx_b, gradBy_b, gradBz_b, R);

    cstone::Vec3<Tc> B_rec;
    for (int k = 0; k < 3; ++k)
    {
        T sa = T(JBR_a[k]);
        T sb = T(JBR_b[k]);
        // slope ratio; a vanishing b-side slope means nothing to reconstruct -> phi(0) = 0
        T A   = (std::abs(sb) > eps) ? sa / sb : T(0);
        T phi = minmodAvg(A);

        Tc rec = B_ab[k] - Tc(T(0.5) * phi) * (Tc(balsi) * JBR_a[k] + Tc(balsj) * JBR_b[k]);

        // overshoot guard (ChaNGa limitOvershoot): reflect a sign flip, then clamp the magnitude to the raw value
        if (rec * B_ab[k] < Tc(0)) { rec = -rec; }
        if (rec * rec > B_ab[k] * B_ab[k]) { rec = B_ab[k]; }

        B_rec[k] = rec;
    }
    return B_rec;
}

//! @brief Tricco & Price (2013, eq. 16) resistivity switch alpha_B = h |∇B| / |B|, clamped to [alpha_min, alpha_max]
template<class T>
HOST_DEVICE_FUN inline T resistivitySwitch(T h, T B_norm, T gradB_norm, T alpha_min, T alpha_max)
{
    T alpha = (B_norm > T(0)) ? h * gradB_norm / B_norm : alpha_max;
    return stl::max(alpha_min, stl::min(alpha, alpha_max));
}

} // namespace sph::magneto
