/*
 * MIT License
 *
 * SPH-EXA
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

/*! @file
 * @brief SPH-EXA application front-end and main function
 *
 * @author Ruben Cabezon <ruben.cabezon@unibas.ch>
 * @author Aurelien Cavelan
 * @author Jose A. Escartin <ja.escartin@gmail.com>
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cstone/domain/domain.hpp"

#include "init/factory.hpp"
#include "io/arg_parser.hpp"
#include "io/factory.hpp"
#include "observables/factory.hpp"
#include "propagator/factory.hpp"
#include "sph/types.hpp"
#include "util/timer.hpp"
#include "util/utils.hpp"

#include "simulation_data.hpp"

#ifdef SPH_EXA_USE_CATALYST2
#include "catalyst_adaptor.h"
using VizAdaptor = viz::CatalystAdaptor;
#elif SPH_EXA_USE_ASCENT
#include "ascent_adaptor.h"
using VizAdaptor = viz::AscentAdaptor;
#endif

#ifdef USE_CUDA
using AccType = cstone::GpuTag;
#else
using AccType = cstone::CpuTag;
#endif

namespace fs = std::filesystem;
using namespace sphexa;

bool                  stopConditionReached(size_t iteration, double time, const std::string& maxStepStr);
bool                  syncedWallClockElapsed(float totalTimeElapsed, float wallClockLimit, float dt);
void                  printHelp(char* binName, int rank);
int                   getNumLocalRanks(int);
sph::NeighborhoodType nbTypeFromName(const std::string_view nbType);

int main(int argc, char** argv)
{
    MPIScope mpi;
    auto [rank, numRanks] = mpi.info();

    const ArgParser parser(argc, (const char**)argv);

    if (parser.exists("-h") || parser.exists("--h") || parser.exists("-help") || parser.exists("--help"))
    {
        printHelp(argv[0], rank);
        return EXIT_SUCCESS;
    }

    using Dataset = SimulationData<AccType>;
    using Domain  = cstone::Domain<sph::SphTypes::KeyType, sph::SphTypes::CoordinateType, AccType>;

    const std::string        initCond     = parser.get("--init");
    const size_t             problemSize  = parser.get("-n", 50);
    const std::string        glassBlock   = parser.get("--glass");
    const std::string        propChoice   = parser.get("--prop", std::string("ve"));
    const std::string        resistivity  = parser.get("--resistivity", std::string("SLR"));
    const std::string        maxStepStr   = parser.get("-s", std::string("200"));
    std::vector<std::string> writeExtra   = parser.getCommaList("--wextra");
    std::vector<std::string> outputFields = parser.getCommaList("-f");
    const bool               ascii        = parser.exists("--ascii");
    const bool               quiet        = parser.exists("--quiet");
    const bool               SLR          = !parser.exists("--no-slr");
    const bool               AVswitches   = parser.exists("--avswitches");
    const bool               haveAvFloor  = parser.exists("--avfloor");
    const int                simDuration  = parser.get("--duration", std::numeric_limits<int>::max());
    const std::string        writeFreqStr = parser.get("-w", std::string("0"));
    const bool               writeEnabled = writeFreqStr != "0" || !writeExtra.empty();
    const std::string        profFreqStr  = parser.get("--profile", maxStepStr);
    const bool               profEnabled  = parser.exists("--profile") || writeEnabled;
    const std::string        pmroot       = parser.get("--pmroot", std::string("")); // /sys/cray/pm_counters
    std::string              outFile      = parser.get("-o", "dump_" + removeModifiers(initCond));
    std::string              profFile     = parser.get("-op", std::string("profile"));
    sph::NeighborhoodType    nbChoice = nbTypeFromName(parser.get("--neighbor-search", std::string("always-traverse")));
    const bool               initFromFile = fs::exists(strBeforeSign(initCond, ":")) || fs::exists(strBeforeSign(initCond, ","));

    const bool isMagneto =
        propChoice == "magneto-ve" || propChoice == "magneto-turb-ve" || propChoice == "magneto-dynamo-ve";

    // the resistivity scheme selects a propagator template specialization, so it has to be resolved before the
    // factory call. alphaBConst is only applied for the Constant scheme.
    using sph::magneto::ResistivityScheme;
    ResistivityScheme resistivityScheme = ResistivityScheme::SLR;
    double            alphaBConst       = 1.0;
    if (resistivity == "switch") { resistivityScheme = ResistivityScheme::Switch; }
    else if (resistivity == "SLR" || resistivity == "slr") { resistivityScheme = ResistivityScheme::SLR; }
    else if (resistivity == "SLRB" || resistivity == "slrb") { resistivityScheme = ResistivityScheme::SLRB; }
    else if (resistivity == "SLRB2" || resistivity == "slrb2") { resistivityScheme = ResistivityScheme::SLRB2; }
    else if (resistivity == "SLRC" || resistivity == "slrc") { resistivityScheme = ResistivityScheme::SLRC; }
    else if (isMagneto)
    {
        try { alphaBConst = std::stod(resistivity); }
        catch (const std::exception&)
        {
            throw std::runtime_error("invalid --resistivity value '" + resistivity +
                                     "': expected \"switch\", \"SLR\", \"SLRB\", \"SLRB2\", \"SLRC\", or a number");
        }
        resistivityScheme = ResistivityScheme::Constant;
    }
    const bool mhdSLR = isMagneto && sph::magneto::usesSLR(resistivityScheme);

    std::ofstream nullOutput("/dev/null");
    std::ostream& output = (quiet || rank) ? nullOutput : std::cout;
    std::ofstream constantsFile(fs::path(outFile).parent_path() / fs::path("constants.txt"));

    //! @brief evaluate user choice for different kind of actions
    auto fileWriter  = fileWriterFactory(ascii, MPI_COMM_WORLD);
    auto fileReader  = fileReaderFactory(ascii, MPI_COMM_WORLD);
    auto simInit     = initializerFactory<Dataset>(initCond, glassBlock, fileReader.get());
    auto propagator  = propagatorFactory<Domain, Dataset>(propChoice, SLR, mhdSLR, AVswitches, output, rank,
                                                         simInit->constants());
    auto observables = observablesFactory<Dataset>(simInit->constants(), constantsFile);

    Dataset simData;
    simData.comm = MPI_COMM_WORLD;

    Timer totalTimer(output);
    MPI_Barrier(MPI_COMM_WORLD);
    totalTimer.start();

    propagator->addCounters(pmroot, getNumLocalRanks(numRanks));
    propagator->activateFields(simData);
    propagator->load(initCond, fileReader.get());
    auto box = simInit->init(rank, numRanks, problemSize, simData, fileReader.get());

    auto& d  = simData.hydro;
    auto& md = simData.magneto;
    if (AVswitches)
    {
        constexpr bool gpu        = cstone::HaveGpu<AccType>{};
        const bool     resetAlpha = !initFromFile || d.alphamin == 1.0;
        d.alphamin                = 0.05;
        if (resetAlpha) { cstone::fill<gpu>(d.alpha.begin(), d.alpha.end(), d.alphamin); }
    }
    if (haveAvFloor) { d.avFloor = parser.get<double>("--avfloor"); }
    if (!AVswitches && initFromFile)
    {
        constexpr bool gpu = cstone::HaveGpu<AccType>{};
        d.alphamin         = 1.0;
        d.alphamax         = 1.0;
        cstone::fill<gpu>(d.alpha.begin(), d.alpha.end(), d.alphamin);
    }
    simData.setOutputFields(outputFields.empty() ? propagator->conservedFields() : outputFields);

    d.setNeighborhoodType(nbChoice);

    if (parser.exists("--G")) { d.g = parser.get<double>("--G"); }
    bool  haveGrav = (d.g != 0.0);
    float theta    = parser.get("--theta", haveGrav ? 0.5f : 1.0f);

    if (isMagneto)
    {
        md.resistivityScheme = resistivityScheme;
        if (resistivityScheme == ResistivityScheme::Constant) { md.alpha_B_const = alphaBConst; }

        if (parser.exists("--arfloor")) { md.arFloor = parser.get<double>("--arfloor"); }
        if (md.alpha_B_min > md.alpha_B_max)
        {
            throw std::runtime_error("alpha_B_min exceeds alpha_B_max");
        }
    }

    if (!parser.exists("-o")) { outFile += fileWriter->suffix(); }
    if (writeEnabled) { writeSettings(simInit->constants(), outFile, fileWriter.get()); }
    if (rank == 0) { std::cout << "Data generated for " << d.numParticlesGlobal << " global particles\n"; }

    uint64_t bucketSizeFocus = 64;
    // ~100 global nodes per rank to decompose the domain with +-1% accuracy
    uint64_t bucketSize = std::max(bucketSizeFocus, d.numParticlesGlobal / (100 * numRanks));
    Domain   domain(rank, numRanks, bucketSize, bucketSizeFocus, theta, MPI_COMM_WORLD, box);
    domain.setGrowthAllocRate(simData.hydro.getAllocGrowthRate());

    propagator->sync(domain, simData);
    if (rank == 0) std::cout << "Domain synchronized, nLocalParticles " << d.x.size() << std::endl;

#ifdef SPHEXA_WITH_VISUALIZATION
    VizAdaptor viz(argc, argv);
#endif

    size_t startIteration    = d.iteration;
    bool   isOutputTriggered = false;

    for (bool keepRunning = true; keepRunning; d.iteration++)
    {
        propagator->computeForces(domain, simData);
        box = domain.box();

        if (propagator->isSynced())
        {
            observables->computeAndWrite(simData, domain.startIndex(), domain.endIndex(), box);
        }

        bool isWallClockReached = syncedWallClockElapsed(totalTimer.elapsed(), simDuration, propagator->stepElapsed());

        isOutputTriggered =
            (isOutputStep(d.iteration, writeFreqStr) || isOutputTime(d.ttot - d.minDt, d.ttot, writeFreqStr) ||
             isExtraOutputStep(d.iteration, d.ttot - d.minDt, d.ttot, writeExtra) ||
             (isWallClockReached && writeEnabled) || isOutputTriggered) &&
            d.iteration > startIteration;

        if (isOutputTriggered && propagator->isSynced())
        {
            fileWriter->addStep(domain.startIndex(), domain.endIndex(), outFile);
            simData.hydro.loadOrStoreAttributes(fileWriter.get());
            simData.magneto.loadOrStoreAttributes(fileWriter.get());
            box.loadOrStore(fileWriter.get());
            propagator->saveFields(fileWriter.get(), domain.startIndex(), domain.endIndex(), simData, box);
            propagator->save(fileWriter.get());
            fileWriter->closeStep();
            isOutputTriggered = false;
        }
        keepRunning = not(stopConditionReached(d.iteration, d.ttot, maxStepStr) || isWallClockReached) ||
                      not propagator->isSynced();

#ifdef SPHEXA_WITH_VISUALIZATION
        viz.execute(d, domain.startIndex(), domain.endIndex());
#endif

        propagator->integrate(domain, simData);
        propagator->printIterationTimings(domain, simData);

        if (isOutputStep(d.iteration, profFreqStr) || isOutputTime(d.ttot - d.minDt, d.ttot, profFreqStr) ||
            isWallClockReached)
        {
            auto fileWriterSeq = fileWriterFactory(ascii, MPI_COMM_WORLD, true);
            if (profEnabled) { propagator->writeMetrics(fileWriterSeq.get(), profFile); }
        }
    }
    totalTimer.step("Total execution time of " + std::to_string(d.iteration - startIteration) + " iterations of " +
                    initCond + " up to t = " + std::to_string(d.ttot));

    constantsFile.close();

    return EXIT_SUCCESS;
}

//! @brief check whether the stop conditions based on evolved time (not wall-clock) or iteration count are reached
bool stopConditionReached(size_t iteration, double time, const std::string& maxStepStr)
{
    bool lastIteration = strIsIntegral(maxStepStr) && iteration >= std::stoull(maxStepStr);
    bool simTimeLimit  = !strIsIntegral(maxStepStr) && time > std::stod(maxStepStr);

    return lastIteration || simTimeLimit;
}

/*! @brief check whether wall clock limit was reached on any rank
 *
 * We do this to account for the fact that the total runtime timestamp might not be taken at exactly the same moment
 * across ranks.
 */
bool syncedWallClockElapsed(float totalTimeElapsed, float wallClockLimit, float dt)
{
    // if total time elapsed is getting close to (within dt) of the limit
    if (totalTimeElapsed + dt > wallClockLimit)
    {
        int isLimitReachedAny = totalTimeElapsed > wallClockLimit;
        mpiAllreduce(MPI_IN_PLACE, &isLimitReachedAny, 1, MPI_SUM, MPI_COMM_WORLD);
        return isLimitReachedAny;
    }
    return false;
}

int getNumLocalRanks(int defValue)
{
    return getenv("SLURM_NTASKS_PER_NODE") == nullptr ? defValue : std::stoi(getenv("SLURM_NTASKS_PER_NODE"));
}

sph::NeighborhoodType nbTypeFromName(const std::string_view nbType)
{
    if (nbType == "always-traverse" || nbType == "t") return sph::NeighborhoodType::alwaysTraverse;
    if (nbType == "full-neighbor-list" || nbType == "f") return sph::NeighborhoodType::fullNeighborList;
    if (nbType == "compressed-full-neighbor-list" || nbType == "fc")
        return sph::NeighborhoodType::compressedFullNeighborList;
    if (nbType == "compressed-half-neighbor-list" || nbType == "hc")
        return sph::NeighborhoodType::compressedHalfNeighborList;
    if (nbType == "clustered-neighbor-list" || nbType == "c") return sph::NeighborhoodType::clusteredNeighborList;
    throw std::invalid_argument(
        "neighbor-search argument must be one of 'always-traverse', 'full-neighbor-list', "
        " 'compressed-full-neighbor-list', 'compressed-half-neighbor-list', or 'clustered-neighbor-list'");
}

void printHelp(char* name, int rank)
{
    if (rank == 0)
    {
        printf("\nUsage:\n\n");
        printf("%s [OPTIONS]\n", name);
        printf("\nWhere possible options are:\n\n");

        printf("\t--init \t\t Test case selection (evrard, sedov, noh, isobaric-cube, wind-shock, turbulence)\n"
               "\t\t\t or an HDF5 file with initial conditions\n\n");
        printf("\t-n NUM \t\t Initialize data with (approx when using glass blocks) NUM^3 global particles [50]\n");
        printf("\t--glass FILE\t Use glass block as template to generate initial x,y,z configuration\n\n");

        printf("\t--theta NUM \t Gravity accuracy parameter [default 0.5 when self-gravity is active]\n\n");

        printf("\t--G NUM \t Gravitational constant [default dependent on test-case selection]\n\n");

        printf("\t--prop STRING \t Choice of SPH propagator [default: modern SPH]. For standard SPH, use \"std\" \n\n");

        printf("\t--resistivity STRING \t Artificial resistivity for the magneto-ve propagator:\n"
               "\t\t\t \"switch\" (Tricco & Price 2013), \"SLR\" (slope-limited reconstruction of B),\n"
               "\t\t\t \"SLRB\"/\"SLRB2\" (SLR + Balsara-like modulation, power 1/2),\n"
               "\t\t\t \"SLRC\" (ChaNGa-style: component-wise minmod limiter + overshoot guard),\n"
               "\t\t\t or a number to set a constant alpha_B [default: SLR]\n\n");

        printf("\t--arfloor NUM \t Floor F in the SLRB/SLRB2 resistivity clamp Lij = max(F, modulator).\n"
               "\t\t\t 1.0 disables the Lij floor [default: 1.0]\n\n");

        printf("\t-s NUM \t\t int(NUM):  Number of iterations (time-steps) [200],\n\
                \t real(NUM): Time of simulation (time-model)\n\n");

        printf("\t--wextra LIST \t Comma-separated list of steps (integers) or ~times (floating point)\n"
               "\t\t\t at which to trigger file output\n"
               "\t\t\t e.g.: --wextra 1,10,0.77 (output at after iteration 1 and 10 and at simulation time 0.77s\n\n");

        printf("\t-w NUM \t\t NUM<=0:    Disable file output [default],\n\
                \t int(NUM):  Dump particle data every NUM iteration steps,\n\
                \t real(NUM): Dump particle data every NUM seconds of simulation (not wall-clock) time \n\n");

        printf("\t-f LIST \t Comma-separated list of field names to write for each dump.\n"
               "\t\t\t e.g: -f x,y,z,h,rho\n"
               "\t\t\t If omitted, the list will be set to all conserved fields,\n"
               "\t\t\t resulting in a restartable output file\n\n");

        printf("\t--ascii \t Dump file in ASCII format [binary HDF5 by default]\n\n");

        printf("\t--outDir PATH \t Path to directory where output will be saved [./].\n\
                \t Note that directory must exist and be provided with ending slash,\n\
                \t e.g: --outDir /home/user/folderToSaveOutputFiles/\n\n");

        printf("\t--quiet \t Don't print anything to stdout\n\n");

        printf("\t--no-slr \t Disable slope-limited reconstruction for artificial-viscosity dissipation\n\n");

        printf("\t--avswitches \t Enable artificial-viscosity switches [disabled by default]\n\n");

        printf("\t--avfloor NUM \t Set the floor F in the SLR/Balsara AV amplitude clamp.\n"
               "\t\t\t F=1 disables the floor [default], F=0.5 is useful for subsonic turbulence.\n\n");

        printf("\t--duration \t Maximum wall-clock run time of the simulation in seconds.[MAX_INT]\n\n");

        printf("\t--profile \t\t Enable profiling output,\n\
                \t Profiling is enabled by default if file output is enabled.\n\n");

        printf("\t--profileFreq NUM \t\t [default]: the profiling data is outputted at the end of the simulation,\n\
                \t NUM<=0:    Disable profiling output,\n\
                \t int(NUM):  Dump profiling data every NUM iteration steps,\n\
                \t real(NUM): Dump profiling data every NUM seconds of simulation (not wall-clock) time \n\n");

        printf("\t--neighbor-search STRING \t Choice of neighborhood search algorithm [always-traverse]\n\
                \t always-traverse:               Do not use neighbor lists; Always traverse the full tree for particle-particle interactions.\n\
                \t full-neighbor-list:            Use a full neighbor list; Expect excessive memory usage. \n\
                \t compressed-full-neighbor-list: Use a compressed full neighbor list; Significantly lower memory usage.\n\
                \t compressed-half-neighbor-list: Use a compressed half (symmetric) neighbor list; Even lower memory usage, but uses atomic ops.\n\
                \t clustered-neighbor-list:       Use a clustered neighbor list; Minimal memory usage.\n\n");
    }
}
