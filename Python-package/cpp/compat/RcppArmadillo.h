// Compatibility header of the Python version of UComp.
//
// The C++ core (cpp/core, an exact copy of the R package's src/) depends on R
// in two places only: `#include <RcppArmadillo.h>` (in qnpp.h) and Rprintf.
// This header is found before any other RcppArmadillo.h (it comes first in the
// include path) and provides both, so the core compiles unchanged:
//   - Armadillo calling BLAS and LAPACK directly (OpenBLAS or Accelerate, with
//     32-bit integers), configured as RcppArmadillo configures it for the R
//     package (32-bit uword);
//   - Armadillo's messages, as in R, go to the console (Python's sys.stdout);
//   - Rprintf writes to sys.stdout (defined in ucomp_core.cpp).
#ifndef UCOMP_PYTHON_RCPPARMADILLO_H
#define UCOMP_PYTHON_RCPPARMADILLO_H

#define ARMA_DONT_USE_WRAPPER
#define ARMA_32BIT_WORD 1
#define ARMA_COUT_STREAM std::cout
#define ARMA_CERR_STREAM std::cout
#include <armadillo>

// printf-like output to Python's sys.stdout
void Rprintf(const char* format, ...);

#endif
