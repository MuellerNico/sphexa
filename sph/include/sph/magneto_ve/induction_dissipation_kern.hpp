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

/*! @file calculates dB/dt with the induction equation, as well as dissipation and correction terms
 *
 * @author Nicolas Mueller
 * @author Helena Schmidt
 */

#pragma once

#include "cstone/cuda/annotation.hpp"
#include "cstone/traversal/ijloop/ijloop.hpp"

#include "sph/kernels.hpp"
#include "sph/table_lookup.hpp"

#include "resistivity.hpp"
#include "mhd_kernels.hpp"

namespace sph::magneto
{
// free parameters in Wissing et al. (2020) model for parabolic div-B cleaning
static constexpr float fclean  = 1.0;
static constexpr float sigma_c = 1.0;

/*! @brief layout of the ijLoop input tuple, see inductionAndDissipationIjLoop
 *
 * The SLR-only block (nc + the 9 B-gradient components) is appended behind the common fields so that the
 * interaction and the postamble can each destructure the slice they need, independent of MhdSLR.
 */
static constexpr std::size_t numInteractionInputs = 22; //!< i, pos, h + vx .. psi_ch
static constexpr std::size_t numPostambleInputs   = 33; //!< the above + dvxdx .. dvzdz, divB_conj, du

template<bool MhdSLR, class T>
struct InductionAndDissipationInteraction
{
    const T*          wh;
    T                 mu_0;
    T                 arFloor; // 1=disabled
    ResistivityScheme scheme;

    template<class ParticleData, class Tc>
    constexpr auto operator()(const ParticleData& iData, const ParticleData& jData, cstone::Vec3<Tc> const& r_ij,
                              T r2) const
    {
        const auto [i, iPos, hi, vxi, vyi, vzi, ci, Bxi, Byi, Bzi, mi, xmassi, kxi, gradhi, c11i, c12i, c13i, c22i,
                    c23i, c33i, alpha_Bi, psi_ch_i] = tupleHead<numInteractionInputs>(iData);
        const auto [j, jPos, hj, vxj, vyj, vzj, cj, Bxj, Byj, Bzj, mj, xmassj, kxj, gradhj, c11j, c12j, c13j, c22j,
                    c23j, c33j, alpha_Bj, psi_ch_j] = tupleHead<numInteractionInputs>(jData);

        T rhoi = kxi * mi / xmassi;
        T rhoj = kxj * mj / xmassj;

        T hiInv  = T(1) / hi;
        T hiInv3 = hiInv * hiInv * hiInv;
        T hjInv  = T(1) / hj;
        T hjInv3 = hjInv * hjInv * hjInv;

        T rx = r_ij[0];
        T ry = r_ij[1];
        T rz = r_ij[2];

        T dist    = std::sqrt(r2);
        T distInv = (i == j) ? T(0) : T(1) / dist;

        T v1 = dist * hiInv;
        T v2 = dist * hjInv;
        T Wi = hiInv3 * lt::lookup(wh, v1);
        T Wj = hjInv3 * lt::lookup(wh, v2);

        cstone::Vec3<Tc> termAi;
        termAi[0] = -(c11i * rx + c12i * ry + c13i * rz) * Wi;
        termAi[1] = -(c12i * rx + c22i * ry + c23i * rz) * Wi;
        termAi[2] = -(c13i * rx + c23i * ry + c33i * rz) * Wi;

        cstone::Vec3<Tc> termAj;
        termAj[0] = -(c11j * rx + c12j * ry + c13j * rz) * Wj;
        termAj[1] = -(c12j * rx + c22j * ry + c23j * rz) * Wj;
        termAj[2] = -(c13j * rx + c23j * ry + c33j * rz) * Wj;
        
        cstone::Vec3<Tc> v_ij          = {vxi - vxj, vyi - vyj, vzi - vzj};
        cstone::Vec3<Tc> vab_cross_rab = cross(v_ij, r_ij);

        T v_sigB      = (i == j) ? T(0) : T(std::sqrt(norm2(vab_cross_rab) / r2));
        // Alternatives (ChaNGa iMagDiffSpeed), pair-averaged. Note: unlike |v_ab x r_ab|, these do not vanish
        // without transverse motion, so alpha_B typically needs to be much smaller (ChaNGa default: 0.02).
        // Alfven speed (iMagDiffSpeed = 1, ChaNGa default):
        // T v_sigB = (i == j) ? T(0)
        //                     : T(0.5) * (std::sqrt((Bxi * Bxi + Byi * Byi + Bzi * Bzi) / (mu_0 * rhoi)) +
        //                                 std::sqrt((Bxj * Bxj + Byj * Byj + Bzj * Bzj) / (mu_0 * rhoj)));
        // fast magnetosonic speed (iMagDiffSpeed = 0):
        // T v_sigB = (i == j) ? T(0)
        //                     : T(0.5) * (std::sqrt(ci * ci + (Bxi * Bxi + Byi * Byi + Bzi * Bzi) / (mu_0 * rhoi)) +
        //                                 std::sqrt(cj * cj + (Bxj * Bxj + Byj * Byj + Bzj * Bzj) / (mu_0 * rhoj)));
        // T v_sigB = ...
        T alpha_B_avg = T(0.5) * (alpha_Bi + alpha_Bj);

        cstone::Vec3<Tc> B_ab{Bxi - Bxj, Byi - Byj, Bzi - Bzj};
        cstone::Vec3<Tc> B_ab_raw = B_ab; // pre-reconstruction, needed for energy conjugate
        T Lij = T(1);

        if constexpr (MhdSLR)
        {
            const auto [nci, dBxdxi, dBxdyi, dBxdzi, dBydxi, dBydyi, dBydzi, dBzdxi, dBzdyi, dBzdzi] =
                tupleTail<numPostambleInputs>(iData);
            const auto [ncj, dBxdxj, dBxdyj, dBxdzj, dBydxj, dBydyj, dBydzj, dBzdxj, dBzdyj, dBzdzj] =
                tupleTail<numPostambleInputs>(jData);

            cstone::Vec3<T> gradBx_i{dBxdxi, dBxdyi, dBxdzi};
            cstone::Vec3<T> gradBy_i{dBydxi, dBydyi, dBydzi};
            cstone::Vec3<T> gradBz_i{dBzdxi, dBzdyi, dBzdzi};
            cstone::Vec3<T> gradBx_j{dBxdxj, dBxdyj, dBxdzj};
            cstone::Vec3<T> gradBy_j{dBydxj, dBydyj, dBydzj};
            cstone::Vec3<T> gradBz_j{dBzdxj, dBzdyj, dBzdzj};

            if (scheme == ResistivityScheme::SLRC)
            {
                // ChaNGa-style: component-wise minmod + overshoot guard, no kappa_ab, no modulation (Lij = 1)
                B_ab = mhdSLRCReconstruct<Tc, T>(r_ij, B_ab, gradBx_i, gradBy_i, gradBz_i, gradBx_j, gradBy_j,
                                                 gradBz_j);
            }
            else
            {
                // SLR: pure reconstruction (balsi=balsj=1, Lij=1). SLRB/SLRB2: Balsara-like modulation.
                T balsi = T(1);
                T balsj = T(1);
                if (scheme == ResistivityScheme::SLRB || scheme == ResistivityScheme::SLRB2)
                {
                    T B_norm_i     = std::sqrt(Bxi * Bxi + Byi * Byi + Bzi * Bzi);
                    T B_norm_j     = std::sqrt(Bxj * Bxj + Byj * Byj + Bzj * Bzj);
                    T gradB_norm_i = std::sqrt(norm2(gradBx_i) + norm2(gradBy_i) + norm2(gradBz_i));
                    T gradB_norm_j = std::sqrt(norm2(gradBx_j) + norm2(gradBy_j) + norm2(gradBz_j));
                    T modulator_i  = (B_norm_i > T(0)) ? hi * gradB_norm_i / B_norm_i : T(1);
                    T modulator_j  = (B_norm_j > T(0)) ? hj * gradB_norm_j / B_norm_j : T(1);
                    modulator_i    = stl::max(T(0), stl::min(modulator_i, T(1))); // clamp to [0,1]
                    modulator_j    = stl::max(T(0), stl::min(modulator_j, T(1)));
                    Lij            = stl::max(arFloor, T(0.5) * (modulator_i + modulator_j));
                    if (scheme == ResistivityScheme::SLRB)
                    {
                        balsi = T(1) - modulator_i;
                        balsj = T(1) - modulator_j;
                    }
                    else // SLRB2
                    {
                        balsi = T(1) - modulator_i * modulator_i;
                        balsj = T(1) - modulator_j * modulator_j;
                    }
                }
                T  eta_crit_i = std::cbrt(T(32) * T(M_PI) / T(3) / T(nci));
                Tc eta_ab     = (v1 < v2) ? v1 : v2; // spacing in units of h
                B_ab += mhdSLRCorrection<Tc, T>(r_ij, eta_ab, eta_crit_i, balsi, balsj, gradBx_i, gradBy_i, gradBz_i,
                                                gradBx_j, gradBy_j, gradBz_j);
            }
        }

        // Conjugate-pair (non-symmetric) artificial resistivity (Price et al. 2018, eqs. 181-182)
        T grkern_i = dot(r_ij, termAi) * distInv / (rhoi * rhoi); // gradient kernel r̂·∇W/ρ²
        T grkern_j = dot(r_ij, termAj) * distInv / (rhoj * rhoj);
        T resistivity_ab = Lij * alpha_B_avg * v_sigB;
        T diss_op = T(0.5) * mj * rhoi * resistivity_ab * (grkern_i + grkern_j);

        cstone::Vec3<Tc> dB_diss = diss_op * B_ab;
        T du_diss = diss_op * dot(B_ab_raw, B_ab);

        // wave cleaning speeds
        T v_alfven2i = (Bxi * Bxi + Byi * Byi + Bzi * Bzi) / (mu_0 * rhoi);
        T c_hi       = fclean * std::sqrt(ci * ci + v_alfven2i);
        T v_alfven2j = (Bxj * Bxj + Byj * Byj + Bzj * Bzj) / (rhoj * mu_0);
        T c_hj       = fclean * std::sqrt(cj * cj + v_alfven2j);

        // constrained divB cleaning (Price et al. 2018, eq. 172), VE-native conjugate of divB_conj
        cstone::Vec3<Tc> divB_clean = rhoi * mj *
                                      (psi_ch_i * c_hi * xmassi * xmassi / (kxi * mi * mi * gradhi) * termAi +
                                       psi_ch_j * c_hj * xmassj * xmassj / (kxj * mj * mj * gradhj) * termAj);

        return std::make_tuple(dB_diss[0], dB_diss[1], dB_diss[2], divB_clean[0], divB_clean[1], divB_clean[2],
                               du_diss);
    }
};

template<class T, class Tc>
struct InductionAndDissipationPostamble
{
    Tc K;
    T  mu_0;

    template<class ParticleData, class Result>
    constexpr auto operator()(const ParticleData& iData, const Result& result) const
    {
        const auto [i, iPos, hi, vxi, vyi, vzi, ci, Bxi, Byi, Bzi, mi, xmassi, kxi, gradhi, c11i, c12i, c13i, c22i,
                    c23i, c33i, alpha_Bi, psi_ch_i, dvxdxi, dvxdyi, dvxdzi, dvydxi, dvydyi, dvydzi, dvzdxi, dvzdyi,
                    dvzdzi, divB_conj_i, dui] = tupleHead<numPostambleInputs>(iData);
        auto [dB_diss_x, dB_diss_y, dB_diss_z, divB_clean_x, divB_clean_y, divB_clean_z, du_diss] = result;

        // Ideal induction equation
        Tc dBxi = -Bxi * (dvydyi + dvzdzi) + Byi * dvxdyi + Bzi * dvxdzi;
        Tc dByi = -Byi * (dvxdxi + dvzdzi) + Bxi * dvydxi + Bzi * dvydzi;
        Tc dBzi = -Bzi * (dvxdxi + dvydyi) + Bxi * dvzdxi + Byi * dvzdyi;

        dBxi += K * (dB_diss_x - divB_clean_x);
        dByi += K * (dB_diss_y - divB_clean_y);
        dBzi += K * (dB_diss_z - divB_clean_z);

        T  rhoi   = kxi * mi / xmassi;
        Tc du_out = dui - T(0.5) * K / (rhoi * mu_0) * du_diss;

        // psi time differential (Wissing et al. 2020)
        T v_alfven2 = (Bxi * Bxi + Byi * Byi + Bzi * Bzi) / (mu_0 * rhoi);
        T ch        = fclean * std::sqrt(ci * ci + v_alfven2);
        T tau_Inv   = (sigma_c * ch) / hi;
        T d_psi_ch_out = -ch * divB_conj_i - psi_ch_i * (tau_Inv + (dvxdxi + dvydyi + dvzdzi) / T(2));

        // Diagnostic outputs: resistive dB/dt and resistive heating
        Tc dB_diss_out_x = K * dB_diss_x;
        Tc dB_diss_out_y = K * dB_diss_y;
        Tc dB_diss_out_z = K * dB_diss_z;
        Tc du_diss_out   = -T(0.5) * K / (rhoi * mu_0) * du_diss;

        return std::make_tuple(dBxi, dByi, dBzi, du_out, d_psi_ch_out, dB_diss_out_x, dB_diss_out_y, dB_diss_out_z,
                               du_diss_out);
    }
};

//! @brief nc and the B-field Jacobian are only read (and need only be allocated) if MhdSLR is true
template<bool MhdSLR, class Neighborhood, class Tc, class T, class Tm>
void inductionAndDissipationIjLoop(
    Neighborhood const& neighborhood, Tc K, Tc mu_0, ResistivityScheme scheme, T arFloor, const T* vx, const T* vy,
    const T* vz, const T* c, const Tc* Bx, const Tc* By, const Tc* Bz, const Tm* m, const T* xm, const T* kx,
    const T* gradh, const T* c11, const T* c12, const T* c13, const T* c22, const T* c23, const T* c33,
    const T* alpha_B, const T* psi_ch, const unsigned* nc, const T* dBxdx, const T* dBxdy, const T* dBxdz,
    const T* dBydx, const T* dBydy, const T* dBydz, const T* dBzdx, const T* dBzdy, const T* dBzdz, const T* dvxdx,
    const T* dvxdy, const T* dvxdz, const T* dvydx, const T* dvydy, const T* dvydz, const T* dvzdx, const T* dvzdy,
    const T* dvzdz, const T* divB_conj, const T* wh, Tc* dBx_dt, Tc* dBy_dt, Tc* dBz_dt, Tc* du, T* d_psi_ch,
    Tc* dB_diss_x, Tc* dB_diss_y, Tc* dB_diss_z, Tc* du_diss)
{
    const auto commonInput =
        std::make_tuple(vx, vy, vz, c, Bx, By, Bz, m, xm, kx, gradh, c11, c12, c13, c22, c23, c33, alpha_B, psi_ch,
                        dvxdx, dvxdy, dvxdz, dvydx, dvydy, dvydz, dvzdx, dvzdy, dvzdz, divB_conj, du);
    const auto output = std::make_tuple(dBx_dt, dBy_dt, dBz_dt, du, d_psi_ch, dB_diss_x, dB_diss_y, dB_diss_z, du_diss);

    // +3 for the index, position and h that the ijLoop prepends. A mismatch here would silently shift
    // every name in the postamble's structured binding.
    static_assert(std::tuple_size_v<decltype(commonInput)> + 3 == numPostambleInputs);

    const auto interaction = InductionAndDissipationInteraction<MhdSLR, T>{wh, T(mu_0), arFloor, scheme};
    const auto postamble   = InductionAndDissipationPostamble<T, Tc>{K, T(mu_0)};

    if constexpr (MhdSLR)
    {
        const auto input = std::tuple_cat(
            commonInput, std::make_tuple(nc, dBxdx, dBxdy, dBxdz, dBydx, dBydy, dBydz, dBzdx, dBzdy, dBzdz));
        neighborhood.ijLoop(input, output, interaction, postamble);
    }
    else { neighborhood.ijLoop(commonInput, output, interaction, postamble); }
}

} // namespace sph::magneto
