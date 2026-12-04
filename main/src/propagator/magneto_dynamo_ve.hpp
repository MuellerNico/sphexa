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

/*! @file Propagator for MHD turbulence driven by a force density field (small-scale dynamo setups)
 *
 * @author Nicolas Mueller
 */

#pragma once

#include <filesystem>

#include "io/arg_parser.hpp"
#include "sph/sph.hpp"
#include "sph/hydro_turb/forcing.hpp"

#include "magneto_ve.hpp"

namespace sphexa::magneto
{

using namespace sph;

template<bool SLR, bool MhdSLR, class DomainType, class DataType>
class MagnetoDynamoProp final : public MagnetoHydroProp<SLR, MhdSLR, DomainType, DataType>
{
    using Base = MagnetoHydroProp<SLR, MhdSLR, DomainType, DataType>;
    using Base::rank_;
    using Base::timer;

    sph::ForcingData<typename DataType::RealType, typename DataType::AcceleratorType> forcingData;

public:
    MagnetoDynamoProp(std::ostream& output, size_t rank, const InitSettings& settings, bool AVswitches)
        : Base(output, rank, AVswitches)
        , forcingData(settings, rank == 0)
    {
    }

    void computeForces(DomainType& domain, DataType& simData) override
    {
        Base::computeForces(domain, simData);
        driveForcing(Base::groups_.view(), simData.hydro, forcingData);
        timer.step("Turbulence Forcing");
    }

    void save(IFileWriter* writer) override { forcingData.loadOrStore(writer); }

    void load(const std::string& initCond, IFileReader* reader) override
    {
        int         step = numberAfterSign(initCond, ":");
        std::string path = removeModifiers(initCond);
        if (!std::filesystem::exists(path)) { return; }

        reader->setStep(path, step, FileMode::independent);
        forcingData.loadOrStore(reader);

        if (rank_ == 0) { std::cout << "Restored forcing state from " << path << ":" << step << std::endl; }
        reader->closeStep();
    }
};

} // namespace sphexa::magneto
