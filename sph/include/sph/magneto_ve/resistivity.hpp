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

/*! @file
 * @brief artificial resistivity option enums for MHD dissipation
 *
 * @author Nicolas Mueller
 */

#pragma once

namespace sph::magneto
{

enum class ArReconstruction : int
{
    None    = 0, //!< raw B_ab
    VanLeer = 1, //!< SLR: scalar van Leer limiter + kappa_ab (García-Senz & Cabezón 2026 analogue)
    Minmod  = 2, //!< SLRC: ChaNGa-style component-wise minmod limiter + overshoot guard
};

enum class ArSignalSpeed : int
{
    Shear  = 0, //!< |v_ab x r_ab| / |r_ab| (Price et al. 2018)
    Alfven = 1, //!< pair-averaged Alfven speed (ChaNGa iMagDiffSpeed = 1)
    Fast   = 2, //!< pair-averaged fast magnetosonic speed (ChaNGa iMagDiffSpeed = 0)
};

} // namespace sph::magneto
