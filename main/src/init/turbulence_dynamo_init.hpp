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
 * @brief Driven subsonic MHD turbulence with a weak seed field (small-scale dynamo), Pakmor et al. 2026
 *
 * @author Nicolas Mueller
 */

#pragma once

#include <cmath>
#include <map>

#include "cstone/sfc/box.hpp"
#include "sph/eos.hpp"

#include "isim_init.hpp"
#include "grid.hpp"
#include "utils.hpp"
#include "turbulence_init.hpp"

namespace sphexa
{

InitSettings TurbulenceDynamoConstants()
{
    return {{"Lbox", 1.0},
            {"rho0", 1.0},
            {"Bmag", 1e-4},
            {"mu_0", 4. * M_PI}, // Gaussian units
            {"eosChoice", sph::EosType::isothermal},
            {"soundSpeedConst", 1.0},
            {"ng0", 100},
            {"ngmax", 150},
            {"minDt", 1e-4},
            {"minDt_m1", 1e-4},
            {"gravConstant", 0.0},
            {"rngSeed", 251299},
            {"stSqrtP0", std::sqrt(2e-4)},
            {"stKmin", 1.0},
            {"stKmax", 3.0},
            {"stHalfSpace", 1.0},
            {"stPrefactor", 2. / 3.},
            {"stSigma", 1.0},
            {"stDecayTime", 1.0},
            {"stDtUpdate", 0.005},
            {"turbulence-dynamo", 1.0}};
}

template<class Dataset>
class TurbulenceDynamo : public ISimInitializer<Dataset>
{
    std::string          glassBlock;
    mutable InitSettings settings_;

public:
    TurbulenceDynamo(std::string initBlock, std::string settingsFile, IFileReader* reader)
        : glassBlock(std::move(initBlock))
        , ISimInitializer<Dataset>(settingsFile)
    {
        Dataset d;
        settings_ = buildSettings(d, TurbulenceDynamoConstants(), settingsFile, reader);
    }

    cstone::Box<typename Dataset::RealType> initImpl(int rank, int numRanks, size_t cbrtNumPart, Dataset& simData,
                                                     IFileReader* reader) const override
    {
        auto& d       = simData.hydro;
        auto& md      = simData.magneto;
        using KeyType = typename Dataset::KeyType;
        using T       = typename Dataset::RealType;

        std::vector<T> xBlock, yBlock, zBlock;
        readTemplateBlock(glassBlock, reader, xBlock, yBlock, zBlock);
        size_t blockSize = xBlock.size();

        int               multi1D            = std::rint(cbrtNumPart / std::cbrt(blockSize));
        cstone::Vec3<int> multiplicity       = {multi1D, multi1D, multi1D};
        size_t            numParticlesGlobal = size_t(multi1D) * multi1D * multi1D * blockSize;

        // box origin at 0, such that the driving modes e^{ik.x} have the same phases as in grid codes
        T              Lbox = settings_.at("Lbox");
        cstone::Box<T> globalBox(0, Lbox, cstone::BoundaryType::periodic);

        auto [keyStart, keyEnd] = equiDistantSfcSegments<KeyType>(rank, numRanks, 100);
        std::vector<T> x, y, z;
        assembleCuboid<T>(keyStart, keyEnd, globalBox, multiplicity, xBlock, yBlock, zBlock, x, y, z);
        d.x = x; // uploads to GPU if active
        d.y = y;
        d.z = z;
        d.resize(d.x.size());
        md.resize(d.x.size());

        settings_["numParticlesGlobal"] = double(numParticlesGlobal);
        BuiltinWriter attributeSetter(settings_);
        d.loadOrStoreAttributes(&attributeSetter);
        md.loadOrStoreAttributes(&attributeSetter);

        constexpr bool gpu   = cstone::HaveGpu<typename Dataset::AcceleratorType>{};
        double         rho0  = settings_.at("rho0");
        double         mPart = rho0 * Lbox * Lbox * Lbox / numParticlesGlobal;
        double         hInit = 0.5 * std::cbrt(3. * d.ng0 * mPart / (4. * M_PI * rho0));

        initFieldsAtRest(d, mPart);
        cstone::fill<gpu>(d.h.begin(), d.h.end(), hInit);
        initTurbulenceMagnetoFields(md, settings_);

        return globalBox;
    }

    [[nodiscard]] const InitSettings& constants() const override { return settings_; }
};

} // namespace sphexa
