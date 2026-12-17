// Compatibility header of the MATLAB version of UComp.
//
// The C++ core (src/core, an exact copy of the R package's src/) depends on R
// in two places only: `#include <RcppArmadillo.h>` (in qnpp.h) and Rprintf.
// This header is found before any other RcppArmadillo.h (it comes first in the
// include path) and provides both, so the core compiles unchanged:
//   - Armadillo with MATLAB's BLAS and LAPACK (64-bit integers; on Windows,
//     names without the trailing underscore, see blas_windows.h), configured
//     as RcppArmadillo configures it for the R package (32-bit uword);
//   - Armadillo's messages, as in R, go to the console (MATLAB's command window);
//   - Rprintf writes to the command window (defined in UComp_mex.cpp).
#ifndef UCOMP_MATLAB_RCPPARMADILLO_H
#define UCOMP_MATLAB_RCPPARMADILLO_H

#define ARMA_DONT_USE_WRAPPER
#define ARMA_BLAS_LONG_LONG
#define ARMA_32BIT_WORD 1
#define ARMA_COUT_STREAM std::cout
#define ARMA_CERR_STREAM std::cout
#ifdef _WIN32
#include "blas_windows.h"   // BLAS and LAPACK names without the trailing underscore
#endif
#include <armadillo>

// printf-like output to MATLAB's command window
void Rprintf(const char* format, ...);

#endif
