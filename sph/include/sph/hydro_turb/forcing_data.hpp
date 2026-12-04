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
 * @brief State of a solenoidal force density field driven by Ornstein-Uhlenbeck processes
 *
 * f(x,t) = prefactor * sum_k Re[ sqrt(P(k)) (N - k (k.N) / k^2) e^{ik.x} ],
 * sqrt(P(k)) = sqrtP0 * max(0, 1 - 4 (k - kmid)^2 / (kmax - kmin)^2), see Pakmor et al. 2026, eqs. 3-7.
 * The OU noise N is advanced at a fixed interval, independent of the hydro time-step.
 *
 * @author Nicolas Mueller
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cstone/cuda/device_vector.h"
#include "cstone/primitives/primitives_acc.hpp"

#include "sph/hydro_turb/phases.hpp"

namespace sph
{

template<class T, class Accelerator>
class ForcingData
{
    using AccVector = std::conditional_t<cstone::HaveGpu<Accelerator>{}, cstone::DeviceVector<T>, std::vector<T>>;

public:
    using RealType = T;

    ForcingData(const std::map<std::string, double>& constants, bool verbose)
        : sqrtP0(constants.at("stSqrtP0"))
        , prefactor(constants.at("stPrefactor"))
        , sigma(constants.at("stSigma"))
        , decayTime(constants.at("stDecayTime"))
        , dtUpdate(constants.at("stDtUpdate"))
        , gen(uint32_t(constants.at("rngSeed")))
    {
        initModes(constants, verbose);
    }

    size_t numDim{3};
    T      sqrtP0;
    T      prefactor;
    //! @brief standard deviation and correlation time of the OU processes
    T sigma;
    T decayTime;
    //! @brief fixed interval between OU updates
    T dtUpdate;

    uint64_t numModes{0};
    //! @brief number of OU updates applied so far, the current noise belongs to time numUpdates * dtUpdate
    uint64_t numUpdates{0};

    std::vector<T> modes;
    std::vector<T> amplitudes;
    //! @brief OU state, 6 real values per mode: (Re, Im) for each dimension
    std::vector<T> noise;
    std::mt19937   gen;

    //! @brief solenoidal projection of the noise, regenerated after each update
    std::vector<T> phasesReal;
    std::vector<T> phasesImag;

    AccVector d_modes;
    AccVector d_amplitudes;
    AccVector d_phasesReal;
    AccVector d_phasesImag;

    //! @brief advance the OU processes to time t, returns true if the noise changed
    bool advance(double t)
    {
        bool updated = false;
        while (double(numUpdates + 1) * dtUpdate <= t)
        {
            updateOU();
            ++numUpdates;
            updated = true;
        }
        if (updated) { project(); }
        return updated;
    }

    template<class Archive>
    void loadOrStore(Archive* ar)
    {
        std::string prefix = "forcing::";
        ar->stepAttribute(prefix + "numModes", &numModes, 1);
        ar->stepAttribute(prefix + "numUpdates", &numUpdates, 1);

        resize(numModes);

        ar->stepAttribute(prefix + "modes", modes.data(), modes.size());
        ar->stepAttribute(prefix + "amplitudes", amplitudes.data(), amplitudes.size());
        ar->stepAttribute(prefix + "noise", noise.data(), noise.size());

        std::stringstream s;
        s << gen;
        std::string engineState = s.str();

        int64_t rngStateSize = ar->stepAttributeSize(prefix + "rngEngineState");
        rngStateSize         = (rngStateSize) ? rngStateSize : int64_t(engineState.size());

        engineState.resize(rngStateSize);
        ar->stepAttribute(prefix + "rngEngineState", engineState.data(), rngStateSize);

        s = std::stringstream{};
        s << engineState;
        s >> gen;

        project();
        uploadModes();
    }

private:
    void resize(size_t n)
    {
        modes.resize(numDim * n);
        amplitudes.resize(n);
        noise.resize(2 * numDim * n);
        phasesReal.resize(numDim * n);
        phasesImag.resize(numDim * n);
    }

    void updateOU()
    {
        T damping = std::exp(-dtUpdate / decayTime);
        T diffuse = sigma * std::sqrt(T(1) - damping * damping);

        std::normal_distribution<T> dist(0, 1);
        for (auto& x : noise)
        {
            x = damping * x + diffuse * dist(gen);
        }
    }

    void project()
    {
        computePhases(numModes, numDim, noise, T(1), modes, phasesReal, phasesImag);
        if constexpr (cstone::HaveGpu<Accelerator>{})
        {
            d_phasesReal = phasesReal;
            d_phasesImag = phasesImag;
        }
    }

    void uploadModes()
    {
        if constexpr (cstone::HaveGpu<Accelerator>{})
        {
            d_modes      = modes;
            d_amplitudes = amplitudes;
        }
    }

    //! @brief integer wave vectors n with kmin <= 2pi|n|/L <= kmax and non-zero amplitude
    void initModes(const std::map<std::string, double>& constants, bool verbose)
    {
        T    Lbox      = constants.at("Lbox");
        T    nMin      = constants.at("stKmin");
        T    nMax      = constants.at("stKmax");
        bool halfSpace = constants.at("stHalfSpace") != 0;

        T twopi = 2.0 * M_PI;
        T kmin  = twopi * nMin / Lbox;
        T kmax  = twopi * nMax / Lbox;
        T kmid  = 0.5 * (kmin + kmax);

        int nRange = int(std::ceil(nMax));
        for (int nx = -nRange; nx <= nRange; ++nx)
        {
            for (int ny = -nRange; ny <= nRange; ++ny)
            {
                for (int nz = -nRange; nz <= nRange; ++nz)
                {
                    bool upper = nx > 0 || (nx == 0 && ny > 0) || (nx == 0 && ny == 0 && nz > 0);
                    if (halfSpace && !upper) { continue; }

                    T kx = twopi * nx / Lbox;
                    T ky = twopi * ny / Lbox;
                    T kz = twopi * nz / Lbox;
                    T k  = std::sqrt(kx * kx + ky * ky + kz * kz);
                    if (k < kmin || k > kmax) { continue; }

                    T parabola = T(1) - T(4) * (k - kmid) * (k - kmid) / ((kmax - kmin) * (kmax - kmin));
                    if (parabola <= T(0)) { continue; }

                    modes.insert(modes.end(), {kx, ky, kz});
                    amplitudes.push_back(sqrtP0 * parabola);
                }
            }
        }
        numModes = amplitudes.size();
        resize(numModes);

        // start from the stationary distribution of the OU process
        std::normal_distribution<T> dist(0, sigma);
        for (auto& x : noise)
        {
            x = dist(gen);
        }

        project();
        uploadModes();

        if (verbose) { std::cout << "Number of forcing modes: " << numModes << std::endl; }
    }
};

} // namespace sph
