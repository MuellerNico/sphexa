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
 * @brief Driving force density accelerations on GPUs
 *
 * @author Nicolas Mueller
 */

#include "cstone/cuda/gpu_config.cuh"
#include "cstone/traversal/groups.hpp"

#include "sph/hydro_turb/stirring.hpp"

namespace sph
{
using cstone::GpuConfig;
using cstone::GroupView;
using cstone::LocalIndex;

template<class Tc, class Tm, class Th, class Ta, class T>
__global__ void computeForcingKernel(GroupView grp, const Tc* x, const Tc* y, const Tc* z, const Tm* m, const Th* kx,
                                     const Th* xm, Ta* ax, Ta* ay, Ta* az, size_t numModes, const T* modes,
                                     const T* phaseReal, const T* phaseImag, const T* amplitudes, T prefactor)
{
    LocalIndex laneIdx = threadIdx.x & (GpuConfig::warpSize - 1);
    LocalIndex warpIdx = (blockDim.x * blockIdx.x + threadIdx.x) >> GpuConfig::warpSizeLog2;
    if (warpIdx >= grp.numGroups) { return; }

    LocalIndex i = grp.groupStart[warpIdx] + laneIdx;
    if (i >= grp.groupEnd[warpIdx]) { return; }

    auto [fx, fy, fz] = stirParticle<Tc, T, T>(3, x[i], y[i], z[i], numModes, modes, phaseReal, phaseImag, amplitudes);

    T norm = prefactor * T(xm[i]) / (T(kx[i]) * T(m[i]));
    ax[i] += norm * fx;
    ay[i] += norm * fy;
    az[i] += norm * fz;
}

template<class Tc, class Tm, class Th, class Ta, class T>
void computeForcingGpu(GroupView grp, const Tc* x, const Tc* y, const Tc* z, const Tm* m, const Th* kx, const Th* xm,
                       Ta* ax, Ta* ay, Ta* az, size_t numModes, const T* modes, const T* phaseReal, const T* phaseImag,
                       const T* amplitudes, T prefactor)
{
    unsigned numThreads       = 256;
    unsigned numWarpsPerBlock = numThreads / GpuConfig::warpSize;
    unsigned numBlocks        = (grp.numGroups + numWarpsPerBlock - 1) / numWarpsPerBlock;

    if (numBlocks == 0) { return; }
    computeForcingKernel<<<numBlocks, numThreads>>>(grp, x, y, z, m, kx, xm, ax, ay, az, numModes, modes, phaseReal,
                                                    phaseImag, amplitudes, prefactor);
}

template void computeForcingGpu(GroupView, const double*, const double*, const double*, const float*, const float*,
                                const float*, float*, float*, float*, size_t, const double*, const double*,
                                const double*, const double*, double);

template void computeForcingGpu(GroupView, const double*, const double*, const double*, const double*, const double*,
                                const double*, double*, double*, double*, size_t, const double*, const double*,
                                const double*, const double*, double);

} // namespace sph
