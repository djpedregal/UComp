#pragma once

/*************************************
 * qnpp.h — quasinewton++
 *
 * Unconstrained quasi-Newton (BFGS) minimization with two local
 * globalization strategies: quasiNewton(), with a choice of two line
 * searches (a simple backtracking-Armijo search, and a more robust
 * bracketing-and-sectioning search implementing the strong Wolfe
 * conditions, Fletcher 2006 "Practical Methods of Optimization", 2.6);
 * and trustRegion(), with a choice of two trust-region subproblem solvers
 * (dogleg, and a subspace method), analogous to MATLAB fminunc's
 * 'trust-region' algorithm. Both find only the local minimum nearest
 * their starting point. globalSearch() sits on top of either one, running
 * many filtered, scattered local solves instead of a single one, for
 * multimodal problems -- analogous to MATLAB's GlobalSearch.
 *
 * Requires Armadillo (http://arma.sourceforge.net). Public interface only;
 * see qnpp.cpp for the implementation. Link against the qnpp library
 * target (see CMakeLists.txt) or compile qnpp.cpp directly.
 *
 * UComp copy of c++_optim/qnpp, changed only to take Armadillo from
 * RcppArmadillo and to print with Rprintf (R packages must not write to
 * stdout).
 ************************************/
#include <RcppArmadillo.h>
#include <functional>

namespace qnpp {

using namespace arma;

// Which line search quasiNewton uses each iteration.
enum class LineSearchMethod {
  Backtracking, // lineSearch: simple backtracking-Armijo
  Fletcher      // lineSearchFletcher: bracketing-and-sectioning, strong Wolfe
};

// Per-parameter constraint code for quasiNewton()/trustRegion()'s
// optional constPar argument: one entry per parameter (same length as
// xNew), value:
//  0  free -- optimized normally.
//  1  concentrated-out -- excluded from the numerical step entirely
//     (search-direction and gradient contributions zeroed at this index
//     every iteration, and excluded from the convergence check). qnpp
//     never moves this parameter; the caller's own objFun/gradFun are
//     responsible for updating its value by whatever external means
//     (e.g. an analytic profile-likelihood formula) between calls. If a
//     concentrated-out parameter's value (however it got there) reaches
//     its own lower bound in parConstraints, qnpp fixes it there (code 2,
//     clamped to that bound) and hands concentrated-out status to
//     whichever free (code 0) parameter is currently furthest from its
//     own lower bound -- a generalization of a mechanism in the external
//     BSMmodel::quasiNewtonBSM (see qnpp.cpp), not a literal port of it.
//  2  constrained -- optimized normally, then clamped into
//     [parConstraints(i,0), parConstraints(i,1)] after every step.
// Leave constPar null (the default) for plain unconstrained behavior --
// this is a strict opt-in, zero-overhead when unused. constPar is a
// pointer, not a reference, specifically so it CAN default to null (a
// non-const reference can't bind to a temporary default argument) and so
// the reassignment above is visible to the caller after the call returns
// (e.g. to know which parameter ended up concentrated). parConstraints is
// an n x 2 matrix, [min, max] per parameter; only rows for constPar == 1
// or 2 are read.

// Minimum searcher: objective + numerically/analytically supplied gradient.
// lineSearchMethod selects which of the two line searches below is used
// each iteration; lineSearchFletcher (the more robust one) is the default.
int quasiNewton(std::function<double(vec &, void *)> objFun,
                std::function<vec(vec &, void *, double, int &)> gradFun,
                vec &xNew, void *inputs, double &objNew, vec &gradNew,
                mat &iHess, bool verbose,
                LineSearchMethod lineSearchMethod = LineSearchMethod::Fletcher,
                uvec *constPar = nullptr,
                const mat &parConstraints = mat());

// Stop criteria for the quasi-Newton loop. Returns a flag:
//  1 gradient tolerance          2 objective-change tolerance
//  3 parameter-change tolerance  4 max iterations reached
//  5 max function evaluations    6 objective failed to decrease
//  7 objective is NaN
int stopCriteria(const vec &crit, double gradNorm, double dObj, double dPar,
                 int nIter, int nOverallFuns);

// BFGS update of the inverse Hessian approximation.
void bfgs(mat &iHess, const vec &dGrad, const vec &dx, int nx, int nIter);

// Backtracking-Armijo line search.
void lineSearch(std::function<double(vec &, void *)> objFun, double &alpha_i,
                vec &x, double &obj, vec &grad, const vec &d, int nIter,
                int &nFuns, void *inputs);

// Fletcher (2006): "Practical Methods of Optimization", section 2.6.
// `cLlik`/`isVar`/`concentratedOutPar`/`innVariance` support the
// log-variance reparameterization used when concentrating variance
// parameters out of a likelihood; pass cLlik = false (isVar and
// concentratedOutPar then unused) for a plain strong-Wolfe line search.
void lineSearchFletcher(std::function<double(vec &, void *)> objFun,
                        std::function<vec(vec &, void *, double, int &)>
                            gradFun,
                        double &alpha_i, vec &x, double &obj, vec &grad,
                        const vec &d, int nIter, int &nFuns, void *inputs,
                        bool cLlik, const uvec &isVar,
                        const uvec &concentratedOutPar, double innVariance,
                        bool verbose);

// Hermite cubic interpolation, used to pick trial step lengths within a
// bracket/section.
void cubicInterpol(const vec &interval, const vec &x, const vec &f,
                   const vec &df, double &alpha);

// Which trust-region subproblem solver trustRegion() uses each iteration.
enum class TrustRegionSubproblem {
  Dogleg,  // doglegStep: Newton step / Cauchy point / segment between them
  Subspace // subspaceStep: (nearly) exact solve within span{-grad, Newton
           // step} -- the family of method (subspace trust region, Byrd,
           // Schnabel & Schultz 1988) MATLAB fminunc's 'trust-region'
           // algorithm uses. Always at least as good a step as Dogleg,
           // since doglegStep's whole path lies inside that same subspace
           // -- Subspace just solves the constrained problem exactly
           // within it instead of only along a restricted 2-segment path.
};

// Trust-region quasi-Newton minimizer (direct BFGS Hessian approximation
// `hess`), analogous to MATLAB fminunc's 'trust-region' algorithm. An
// alternative globalization strategy to quasiNewton()'s line searches:
// instead of choosing a direction and then searching along it, each
// iteration solves for the best step within an adaptively-sized trust
// region (via `subproblem`), so it needs no line search at all. Same
// stop-criteria tolerances and flag meanings as quasiNewton() (see
// stopCriteria), except flag 6 here means the trust region has collapsed
// (shrunk below a numerical-noise radius) rather than "objective failed
// to decrease" — a rejected trial step is the normal, expected response
// to a poor step, not a failure.
// constPar/parConstraints have the same meaning as for quasiNewton()
// (see the comment above it); constPar == 1 (concentrated-out) zeroes
// the gradient and resulting step at that index each iteration instead
// of a search direction (trustRegion has no direction of its own until
// the subproblem solver produces one), and constPar == 2 (constrained)
// clamps xNew into parConstraints after every accepted step.
int trustRegion(std::function<double(vec &, void *)> objFun,
                std::function<vec(vec &, void *, double, int &)> gradFun,
                vec &xNew, void *inputs, double &objNew, vec &gradNew,
                mat &hess, bool verbose,
                TrustRegionSubproblem subproblem =
                    TrustRegionSubproblem::Subspace,
                uvec *constPar = nullptr,
                const mat &parConstraints = mat());

// Direct BFGS update of the Hessian approximation (dual of bfgs(), which
// updates the inverse). Used by trustRegion().
void bfgsHessian(mat &hess, const vec &dGrad, const vec &dx, int nx,
                 int nIter);

// Solves the trust-region subproblem min_p g'p + 0.5*p'*hess*p s.t.
// ||p|| <= delta via the dogleg method (Powell 1970; Nocedal & Wright,
// "Numerical Optimization", Algorithm 4.1/4.3): the unconstrained Newton
// step if it fits inside the region, the steepest-descent (Cauchy) step
// truncated to the boundary if even that doesn't fit, or a point on the
// segment joining them otherwise. Used by trustRegion().
void doglegStep(const vec &grad, const mat &hess, double delta, vec &p);

// Solves the same trust-region subproblem as doglegStep, but (nearly)
// exactly within the 2D subspace spanned by the steepest-descent
// direction and the Newton direction (Nocedal & Wright, "Numerical
// Optimization", section 4.3/7.1; Byrd, Schnabel & Schultz 1988): reduces
// to a 2x2 eigenproblem plus a 1D root-find (bisection) for the
// trust-region Lagrange multiplier when the unconstrained 2D minimizer
// doesn't fit inside the region. Falls back to the 1D steepest-descent
// solution (Cauchy point, truncated to the boundary if needed) when a
// Newton direction isn't available (hess singular) or is parallel to the
// gradient. Used by trustRegion().
void subspaceStep(const vec &grad, const mat &hess, double delta, vec &p);

// Which local solver globalSearch() refines each surviving trial point
// with.
enum class LocalSolver { QuasiNewton, TrustRegion };

// Result of globalSearch(): the best local minimum found, plus a little
// bookkeeping on how much work it took.
struct GlobalSearchResult {
  vec x;
  double obj;
  int flag;          // flag from whichever local solve found `x`
  int nTrialPoints;  // scatter points generated and scored in stage 1
  int nLocalSolves;  // full local solves actually run (x0's plus survivors)
};

// Multi-start global-optimization heuristic, analogous to MATLAB's
// GlobalSearch (Global Optimization Toolbox): quasiNewton()/trustRegion()
// only ever find the local minimum nearest their starting point (see
// examples/rastrigin.cpp, ackley.cpp, sixhumpcamel.cpp for that in
// action) -- globalSearch() runs many, filtered, local solves instead of
// one to substantially improve the odds of finding the true global
// minimum. Like MATLAB's GlobalSearch, this is a heuristic with no
// optimality guarantee (none is possible for a general nonconvex
// problem), not a certificate.
//
// Algorithm (Ugray et al. 2007, the method GlobalSearch documents itself
// as implementing): (1) run the local solver from the caller's own x0.
// (2) generate numTrialPoints scatter points uniformly at random within
// [lb, ub] and score each with one objFun call (no local solve yet).
// (3) visit the scatter points in order of decreasing merit (best score
// first); skip any within a basin-radius distance (1% of the [lb, ub]
// diagonal) of an already-found local minimum -- it's very likely to
// re-converge to the same place, wasting a local solve -- and run the
// local solver from every survivor, up to min(numTrialPoints, 200) local
// solves total. Returns the best of everything found.
//
// [lb, ub] bound the scatter search only; qnpp's local solvers are
// themselves unconstrained (exactly as when GlobalSearch is paired with
// an unconstrained MATLAB local solver), so a local solve can still end
// up outside [lb, ub] if the objective genuinely pulls it there.
GlobalSearchResult globalSearch(
    std::function<double(vec &, void *)> objFun,
    std::function<vec(vec &, void *, double, int &)> gradFun, vec x0,
    const vec &lb, const vec &ub, void *inputs,
    LocalSolver solver = LocalSolver::TrustRegion, int numTrialPoints = 1000,
    bool verbose = false);

} // namespace qnpp
