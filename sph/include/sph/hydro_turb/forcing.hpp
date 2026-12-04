/*
 * MIT License
 *
 * Copyright (c) 2026 CSCS, ETH Zurich, University of Basel, University of Zurich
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

/*! @file
 * @brief Add the acceleration f(x)/rho of a driving force density field to the particles
 *
 * @author Nicolas Mueller
 */

#pragma once

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/traversal/groups.hpp"

#include "sph/hydro_turb/forcing_data.hpp"
#include "sph/hydro_turb/stirring.hpp"

namespace sph
{

//! @brief a_i += prefactor * f(x_i) / rho_i, with the VE density rho_i = kx_i m_i / xm_i
template<class Tc, class Tm, class Th, class Ta, class T>
void computeForcing(cstone::GroupView grp, const Tc* x, const Tc* y, const Tc* z, const Tm* m, const Th* kx,
                    const Th* xm, Ta* ax, Ta* ay, Ta* az, size_t numModes, const T* modes, const T* phaseReal,
                    const T* phaseImag, const T* amplitudes, T prefactor)
{
#pragma omp parallel for schedule(static)
    for (cstone::LocalIndex gi = 0; gi < grp.numGroups; ++gi)
    {
        for (cstone::LocalIndex i = grp.groupStart[gi]; i < grp.groupEnd[gi]; ++i)
        {
            auto [fx, fy, fz] =
                stirParticle<Tc, T, T>(3, x[i], y[i], z[i], numModes, modes, phaseReal, phaseImag, amplitudes);

            T norm = prefactor * T(xm[i]) / (T(kx[i]) * T(m[i]));
            ax[i] += norm * fx;
            ay[i] += norm * fy;
            az[i] += norm * fz;
        }
    }
}

template<class Tc, class Tm, class Th, class Ta, class T>
extern void computeForcingGpu(cstone::GroupView grp, const Tc* x, const Tc* y, const Tc* z, const Tm* m, const Th* kx,
                              const Th* xm, Ta* ax, Ta* ay, Ta* az, size_t numModes, const T* modes, const T* phaseReal,
                              const T* phaseImag, const T* amplitudes, T prefactor);

//! @brief advance the driving to the current time and add the driving acceleration
template<class Dataset>
void driveForcing(cstone::GroupView grp, Dataset& d,
                  ForcingData<typename Dataset::RealType, typename Dataset::AcceleratorType>& forcing)
{
    forcing.advance(d.ttot);

    if constexpr (cstone::HaveGpu<typename Dataset::AcceleratorType>{})
    {
        computeForcingGpu(grp, rawPtr(d.x), rawPtr(d.y), rawPtr(d.z), rawPtr(d.m), rawPtr(d.kx), rawPtr(d.xm),
                          rawPtr(d.ax), rawPtr(d.ay), rawPtr(d.az), forcing.numModes, rawPtr(forcing.d_modes),
                          rawPtr(forcing.d_phasesReal), rawPtr(forcing.d_phasesImag), rawPtr(forcing.d_amplitudes),
                          forcing.prefactor);
        syncGpu();
    }
    else
    {
        computeForcing(grp, d.x.data(), d.y.data(), d.z.data(), d.m.data(), d.kx.data(), d.xm.data(), d.ax.data(),
                       d.ay.data(), d.az.data(), forcing.numModes, forcing.modes.data(), forcing.phasesReal.data(),
                       forcing.phasesImag.data(), forcing.amplitudes.data(), forcing.prefactor);
    }
}

} // namespace sph
