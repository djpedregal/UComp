#include "qnpp.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace qnpp {

using namespace arma;

// Relative objective/parameter change, with a floor on the denominator so
// the criterion degrades gracefully to an absolute-change test instead of
// dividing by (near) zero once oldVal/xOld approaches the optimum -- which
// happens for every f* = 0 benchmark in examples/ (Rosenbrock, Himmelblau,
// Beale, Rastrigin all have a zero-valued minimum). Without the floor,
// reaching an old value/coordinate that's exactly 0 produces a literal
// 0/0 = NaN on the next iteration, which stopCriteria's isnan(dObj) check
// then misreports as flag 7 ("objective is NaN") even on a perfect,
// exact convergence; and even short of exact zero, dividing by a merely
// tiny denominator makes the ratio dominated by floating-point noise well
// before it's numerically meaningless as a stopping test.
static double relChange(double oldVal, double newVal) {
  return (oldVal - newVal) / std::max(std::abs(oldVal), 1.0);
}

static double relChange(const vec &xOld, const vec &xNew) {
  return mean(abs(xOld - xNew) / clamp(abs(xOld), 1.0, datum::inf));
}

// Generalizes a mechanism from the external BSMmodel::quasiNewtonBSM (see
// the constPar/parConstraints doc comment in qnpp.h): if a concentrated-out
// (code 1) parameter has reached its own lower bound, fix it there (code
// 2, clamped to that bound) and hand concentrated-out status to whichever
// free (code 0) parameter is currently furthest from its own lower bound
// -- BSMmodel's own criterion is "largest variance", which in log-variance
// terms is exactly "furthest from a natural lower bound", so this is a
// direct generalization, not a different rule. Mutates constPar and xNew
// in place; returns true if any reassignment happened, so callers know to
// re-derive their frozen/bounded index caches (and to re-evaluate
// obj/grad, since xNew may have changed).
static bool reassignConcentratedOut(uvec &constPar, const mat &parConstraints,
                                    vec &xNew) {
  bool changed = false;
  uvec concentrated = find(constPar == 1);
  for (uword idx : concentrated) {
    if (xNew(idx) <= parConstraints(idx, 0)) {
      xNew(idx) = parConstraints(idx, 0);
      constPar(idx) = 2;
      uvec freeIdx = find(constPar == 0);
      if (!freeIdx.is_empty()) {
        vec lowerBounds = parConstraints.col(0);
        uword best = freeIdx(index_max(xNew(freeIdx) - lowerBounds(freeIdx)));
        constPar(best) = 1;
      }
      changed = true;
    }
  }
  return changed;
}

// Minimum searcher: objective + numerically/analytically supplied gradient.
int quasiNewton(
    std::function<double(vec &x, void *inputs)> objFun,
    std::function<vec(vec &x, void *inputs, double obj, int &nFuns)> gradFun,
    vec &xNew, void *inputs, double &objNew, vec &gradNew, mat &iHess,
    bool verbose, LineSearchMethod lineSearchMethod, uvec *constPar,
    const mat &parConstraints) {
  int nx = xNew.n_elem, flag = 0, nOverallFuns, nFuns = 0, nIter = 0;
  double objOld, alpha_i;
  vec gradOld(nx), xOld = xNew, d(nx);
  // crit: Criteria to stop quasi-Newton:
  // Gradient
  // Difference in obj function
  // Difference in parameter values
  // Maximum number of iterations
  // Maximum number of function evaluations
  vec crit(5);
  crit(0) = 1e-8;
  crit(1) = 1e-12;
  crit(2) = 1e-6;
  crit(3) = 1000;
  crit(4) = 20000;

  // See the constPar/parConstraints doc comment in qnpp.h. `frozen`
  // (code 1) parameters are excluded from every step below by zeroing
  // their search-direction and gradient contributions -- not by
  // decoupling iHess itself, since forcing d/gradNew to exactly 0 at
  // those indices is already sufficient on its own to guarantee xNew
  // never moves there, regardless of what iHess's off-diagonal coupling
  // would otherwise have produced. `bounded` (code 2) parameters are
  // clamped into parConstraints after every step, with obj/grad
  // recomputed at the clamped point when clamping actually changed
  // anything, so the BFGS update never sees a (x, grad) pair that
  // doesn't genuinely correspond to each other.
  bool constrained = constPar != nullptr && !constPar->is_empty();
  uvec frozen, bounded;
  if (constrained) {
    reassignConcentratedOut(*constPar, parConstraints, xNew);
    frozen = find(*constPar == 1);
    bounded = find(*constPar == 2);
    for (uword idx : bounded) {
      if (xNew(idx) < parConstraints(idx, 0))
        xNew(idx) = parConstraints(idx, 0);
      else if (xNew(idx) > parConstraints(idx, 1))
        xNew(idx) = parConstraints(idx, 1);
    }
  }

  objNew = objFun(xNew, inputs);
  gradNew = gradFun(xNew, inputs, objNew, nFuns);
  nOverallFuns = nFuns + 1;
  if (constrained)
    gradNew(frozen).fill(0);
  iHess.eye(nx, nx);
  if (mean(abs(gradNew)) < crit(0)) {
    // Starting point is already at (or extremely near) a stationary
    // point -- report success immediately rather than entering the main
    // loop. This isn't just a shortcut: it also guards the iHess scaling
    // just below, which divides by norm(gradNew) and would otherwise
    // produce an Inf/NaN-filled iHess (and a spurious flag-7 "NaN
    // objective" a couple of iterations later) whenever gradNew is
    // exactly zero -- as it genuinely is at x = 0 for Schwefel's
    // function (x*sin(sqrt(|x|)) is odd, so its derivative vanishes
    // there even though x = 0 is far from the global minimum). Found via
    // examples/schwefel.cpp.
    return 1;
  }
  // Scale the initial inverse-Hessian guess so the first search direction
  // -iHess*grad has unit norm: an unscaled identity leaves the first step
  // sized to the raw gradient magnitude, which is a poor starting guess for
  // both line searches (lineSearchFletcher's own first trial step is a
  // fixed alpha = 1). bfgs() fully replaces iHess after the first
  // successful step, so this only affects iteration 1.
  iHess /= norm(gradNew);
  // Head of table
  if (verbose) {
    Rprintf(" Iter FunEval  Objective       Step\n");
    Rprintf("%5.0i %5.0i %12.5f %12.5f\n", nIter, nOverallFuns, objNew, 1.0);
  }
  // Main loop
  do {
    nIter++;
    // Search direction
    d = -iHess * gradNew;
    if (constrained)
      d(frozen).fill(0);
    // Line Search
    xOld = xNew;
    gradOld = gradNew;
    objOld = objNew;
    alpha_i = 0.5;
    if (lineSearchMethod == LineSearchMethod::Fletcher) {
      // cLlik = false: plain strong-Wolfe search (no concentrated-out
      // variance reparameterization); lineSearchFletcher updates gradNew
      // itself, so no separate gradFun call is needed afterwards.
      lineSearchFletcher(objFun, gradFun, alpha_i, xNew, objNew, gradNew, d,
                         nIter, nFuns, inputs, false, uvec(), uvec(), 1.0,
                         verbose);
      nOverallFuns = nOverallFuns + nFuns;
    } else {
      lineSearch(objFun, alpha_i, xNew, objNew, gradNew, d, nIter, nFuns,
                 inputs);
      nOverallFuns = nOverallFuns + nFuns;
      gradNew = gradFun(xNew, inputs, objNew, nFuns);
      nOverallFuns = nOverallFuns + nFuns;
    }
    if (constrained) {
      // Dynamic reassignment first (it can itself fix a parameter at its
      // lower bound, so `bounded` may grow before the clamp loop below
      // runs), then clamp constrained (code 2) parameters back into
      // range; re-evaluate at the (possibly) changed point if either step
      // actually changed anything, so obj/grad stay consistent with the
      // reported/used xNew (feeding bfgs() a (dx, dGrad) pair from
      // mismatched points would corrupt its curvature estimate).
      bool changed = reassignConcentratedOut(*constPar, parConstraints, xNew);
      if (changed) {
        frozen = find(*constPar == 1);
        bounded = find(*constPar == 2);
      }
      for (uword idx : bounded) {
        if (xNew(idx) < parConstraints(idx, 0)) {
          xNew(idx) = parConstraints(idx, 0);
          changed = true;
        } else if (xNew(idx) > parConstraints(idx, 1)) {
          xNew(idx) = parConstraints(idx, 1);
          changed = true;
        }
      }
      if (changed) {
        objNew = objFun(xNew, inputs);
        nOverallFuns += 1;
        gradNew = gradFun(xNew, inputs, objNew, nFuns);
        nOverallFuns += nFuns;
      }
      gradNew(frozen).fill(0);
    }
    // Verbose
    if (verbose) {
      Rprintf("%5.0i %5.0i %12.5f %12.5f\n", nIter, nOverallFuns, objNew,
             alpha_i);
    }
    // Stop Criteria
    flag = stopCriteria(crit, mean(abs(gradNew)), relChange(objOld, objNew),
                        relChange(xOld, xNew), nIter, nOverallFuns);
    if (flag > 5) {
      gradNew = gradOld;
      xNew = xOld;
      objNew = objFun(xNew, inputs);
    }
    // Inverse Hessian BFGS update
    if (!flag) {
      bfgs(iHess, gradNew - gradOld, xNew - xOld, nx, nIter);
    }
  } while (!flag);
  return flag;
}

// Stop criteria in non-linear search
int stopCriteria(const vec &crit, double gradNorm, double dObj, double dPar,
                 int nIter, int nOverallFuns) {
  int flag = 0;
  // Stop criteria flags:
  // Gradient
  // Difference in obj function
  // Difference in parameter values
  // Maximum number of iterations
  // Maximum number of function evaluations
  // Unable to decrease objective function in gradient direction
  // objective function with nan value
  if (gradNorm < crit(0))
    flag = 1;
  else if (std::abs(dObj) < crit(1))
    flag = 2;
  // An objective that went up is a failed step, even if the step was tiny:
  // checked before the parameter tolerance so the caller restores xOld
  else if (dObj < 0)
    flag = 6;
  else if (dPar < crit(2))
    flag = 3;
  else if (nIter > crit(3))
    flag = 4;
  else if (nOverallFuns > crit(4))
    flag = 5;
  if (std::isnan(dObj))
    flag = 7;

  return flag;
}

// BFGS update of inverse Hessian
void bfgs(mat &iHess, const vec &dGrad, const vec &dx, int nx, int nIter) {
  vec dxdGrad(1), iHessdGrad(nx);

  dxdGrad = dx.t() * dGrad;
  // Curvature condition: applying the BFGS update when dx^T*dGrad isn't
  // sufficiently positive can make iHess indefinite, producing a
  // non-descent direction on the next iteration (the line search then has
  // nowhere useful to go). This can happen even with a Wolfe-condition
  // line search, e.g. lineSearchFletcher's round-off safeguard can return
  // a step satisfying sufficient decrease without the full curvature
  // guarantee. Skip the update and keep the previous iHess instead of
  // risking that, matching the standard BFGS "skip rule".
  if (dxdGrad(0) <= 1e-10 * norm(dx) * norm(dGrad))
    return;
  if (nIter == 1)
    iHess = as_scalar(dxdGrad / (dGrad.t() * dGrad)) * eye(nx, nx);
  iHessdGrad = iHess * dGrad;
  iHess = iHess +
          as_scalar((1 + dGrad.t() * iHessdGrad / dxdGrad) / dxdGrad) * dx *
              dx.t() -
          (dx * iHessdGrad.t() + iHessdGrad * dx.t()) / dxdGrad(0, 0);
}

// Backtracking-Armijo line search
void lineSearch(std::function<double(vec &x, void *inputs)> objFun,
                double &alpha_i, vec &x, double &obj, vec &grad, const vec &d,
                int nIter, int &nFuns, void *inputs) {
  float beta = 0.1, tau = 0.5;
  vec dir, x0 = x, aux(2);
  double obj0;

  // Initialising variables
  nFuns = 0;
  aux(0) = 1 / norm(grad);
  aux(1) = 1;
  obj0 = obj;
  if (nIter == 1)
    alpha_i = min(aux) / tau;
  else
    alpha_i = 1 / tau; // Normally this is 1 / tau
  nFuns = 0;
  dir = beta * grad.t() * d;
  // Main loop
  do {
    alpha_i *= tau;
    x = x0 + alpha_i * d;
    if (x.is_finite()) {
      obj = objFun(x, inputs);
    } else {
      obj = datum::nan;
    }
    nFuns += 1;
  // A nan objective (e.g. a step that overflows a parameter transformation)
  // is a failed trial: keep backtracking instead of accepting it
  } while ((std::isnan(obj) || obj > obj0 + alpha_i * dir(0)) && alpha_i > 1e-5 && nFuns < 1001);
}

// Fletcher (2006): "Practical Methods of Optimization", section 2.6
void lineSearchFletcher(
    std::function<double(vec &x, void *inputs)> objFun,
    std::function<vec(vec &x, void *inputs, double obj, int &nFuns)> gradFun,
    double &alpha_i, vec &x, double &obj, vec &grad, const vec &d, int nIter,
    int &nFuns, void *inputs, bool cLlik, const uvec &isVar,
    const uvec &concentratedOutPar, double innVariance, bool verbose) {
  float ro = 0.01, t1 = 9, t2 = 0.1, t3 = 0.5, sigma = 0.9;
  int maxit = 12, nF;
  double mu;
  vec x0 = x, dfi(maxit), alpha(maxit), ai(maxit), bi(maxit), fi(maxit),
      interval(2), fa(maxit), dfa(maxit), fb(maxit), dfb(maxit), aux1(2),
      aux2(2), aux3(2);
  fi(0) = obj;
  dfi.row(0) = grad.t() * d;
  alpha(0) = 0;
  alpha(1) = 1;
  nFuns = 0;
  if (dfi(0) > 0) {
    if (verbose)
      Rprintf("Wrong descent condition!!\n");
    return;
  }
  if (std::isnan(fi(0))) {
    return;
  }
  mu = (-1e20 - fi(0)) / (ro * dfi(0));
  ////////////////////
  // BRAKETING
  ////////////////////
  int i;
  for (i = 1; i < maxit - 1; i++) {

    alpha_i = alpha(i);
    x = x0 + alpha(i) * d;
    obj = objFun(x, inputs);
    fi(i) = obj;
    nFuns++;
    if (std::isnan(fi(i))) {
      return;
    }
    // Estimating gradient
    vec xU = x;
    if (cLlik)
      xU(isVar) = log(exp(2 * x(isVar)) * innVariance) / 2;
    grad = gradFun(xU, inputs, fi(i), nF);
    nFuns += nF;
    if (cLlik) {
      grad(concentratedOutPar).fill(0);
    }
    dfi.row(i) = grad.t() * d;
    // End of estimating gradient
    if (fi(i) < -1e20) {
      return;
    }
    if (fi(i) > fi(0) + alpha(i) * ro * dfi(0) || fi(i) > fi(0)) {
      ai(i) = alpha(i - 1);
      bi(i) = alpha(i);
      break;
    }
    if (std::abs(dfi(i)) <= -sigma * dfi(0)) {
      return;
    } else if (dfi(i) >= 0) {
      ai(i) = alpha(i);
      bi(i) = alpha(i - 1);
      break;
    }
    if (mu <= 2 * alpha_i - alpha(0)) {
      alpha(i + 1) = mu;
    } else {
      interval(0) = 2 * alpha(i) - alpha(i - 1);
      interval(1) = std::min(mu, alpha(i) + t1 * (alpha(i) - alpha(i - 1)));
      cubicInterpol(interval, alpha(span(i - 1, i)), fi(span(i - 1, i)),
                    dfi(span(i - 1, i)), alpha_i);
      alpha(i + 1) = alpha_i;
    }
  }
  ////////////////////
  // SECTIONING
  ////////////////////
  // Keep narrowing the bracket [ai(k), bi(k)] until a step satisfying the
  // strong Wolfe conditions is accepted (an early `return` above) or the
  // maxit budget is exhausted — not a fixed 3 tries. A hardcoded small
  // iteration count here made the search give up (and silently return
  // whatever the last, possibly non-improving, trial point was) well
  // before the bracket had actually narrowed enough on hard problems.
  for (int k = i; k < maxit - 1; k++) {
    // Evaluating function and gradient for fa(k)
    x = x0 + ai(k) * d;
    obj = objFun(x, inputs);
    fa(k) = obj;
    nFuns++;
    // Estimating gradient
    vec xU = x;
    if (cLlik)
      xU(isVar) = log(exp(2 * x(isVar)) * innVariance) / 2;
    grad = gradFun(xU, inputs, fa(k), nF);
    nFuns += nF;
    if (cLlik) {
      grad(concentratedOutPar).fill(0);
    }
    dfa.row(k) = grad.t() * d;
    // Evaluating function and gradient for fb(k)
    x = x0 + bi(k) * d;
    obj = objFun(x, inputs);
    fb(k) = obj;
    nFuns++;
    // Estimating gradient
    xU = x;
    if (cLlik)
      xU(isVar) = log(exp(2 * x(isVar)) * innVariance) / 2;
    grad = gradFun(xU, inputs, fb(k), nF);
    nFuns += nF;
    if (cLlik) {
      grad(concentratedOutPar).fill(0);
    }
    dfb.row(k) = grad.t() * d;
    // interpolating
    interval(0) = ai(k) + t2 * (bi(k) - ai(k));
    interval(1) = bi(k) - t3 * (bi(k) - ai(k));
    aux1.row(0) = ai(k);
    aux1.row(1) = bi(k);
    aux2.row(0) = fa(k);
    aux2.row(1) = fb(k);
    aux3.row(0) = dfa(k);
    aux3.row(1) = dfb(k);
    cubicInterpol(interval, aux1, aux2, aux3, alpha_i);
    // Sectioning did not work
    if (std::isnan(alpha_i)) {
      obj = datum::nan;
      return;
    }
    alpha(k) = alpha_i;
    // Evaluating function and gradient for fa(k)
    x = x0 + alpha_i * d;
    obj = objFun(x, inputs);
    fi.row(k) = obj;
    nFuns++;
    // Estimating gradient
    xU = x;
    if (cLlik)
      xU(isVar) = log(exp(2 * x(isVar)) * innVariance) / 2;
    grad = gradFun(xU, inputs, fi(k), nF);
    nFuns += nF;
    if (cLlik) {
      grad(concentratedOutPar).fill(0);
    }
    dfi.row(k) = grad.t() * d;
    ////////end of estimating function and gradient
    if (fi(k) > fi(0) + ro * alpha(k) * dfi(0) || fi(k) >= fa(k)) {
      ai(k + 1) = ai(k);
      bi(k + 1) = alpha(k);
    } else {
      if (std::abs(dfi(k)) <= -sigma * dfi(0)) {
        alpha_i = alpha(k);
        return;
      }
      ai(k + 1) = alpha(k);
      if ((bi(k) - ai(k)) * dfi(k) >= 0) {
        bi(k + 1) = ai(k);
      } else {
        bi(k + 1) = bi(k);
      }
      if ((ai(k) - alpha(k)) * dfa(k) <= sqrt(1e-20)) {
        if (verbose)
          Rprintf("Warning: round-off error, stop line search!!\n");
        return;
      }
    }
  }
}

// Cubic interpolation
void cubicInterpol(const vec &interval, const vec &x, const vec &f,
                   const vec &df, double &alpha) {
  double dx = x(1) - x(0), final;
  vec dfm = dx * df, coeff(4), limits(3), z(3);
  // Hermite interpoland coeffs
  coeff(0) = f(0);
  coeff(1) = dfm(0);
  coeff(2) = 3 * (f(1) - f(0)) - 2 * dfm(0) - dfm(1);
  coeff(3) = dfm(0) + dfm(1) - 2 * (f(1) - f(0));
  // limits
  limits(span(0, 1)) = (interval - x(0)) / dx;
  // interpolation
  limits(2) = (-coeff(2) + sqrt(pow(coeff(2), 2) - 3 * coeff(3) * dfm(0))) /
              (3 * coeff(3));
  limits(2) = std::max(limits(2), limits(0));
  limits(2) = std::min(limits(2), limits(1));
  z = coeff(0) + coeff(1) * limits + coeff(2) * pow(limits, 2) +
      coeff(3) * pow(limits, 3);
  uvec index = find((z - min(z)) == 0);
  if (index.is_empty()) { // Sectioning did not work
    alpha = datum::nan;
  } else {
    final = limits(index(0));
    alpha = x(0) + final * dx;
  }
}

// Direct BFGS update of the Hessian approximation
void bfgsHessian(mat &hess, const vec &dGrad, const vec &dx, int nx,
                 int nIter) {
  vec dxdGrad(1), hessDx(nx);

  dxdGrad = dx.t() * dGrad;
  // Same curvature skip rule as bfgs(): see the comment there.
  if (dxdGrad(0) <= 1e-10 * norm(dx) * norm(dGrad))
    return;
  if (nIter == 1)
    hess = as_scalar((dGrad.t() * dGrad) / dxdGrad) * eye(nx, nx);
  hessDx = hess * dx;
  hess = hess - (hessDx * hessDx.t()) / as_scalar(dx.t() * hessDx) +
         (dGrad * dGrad.t()) / dxdGrad(0, 0);
}

// Dogleg trust-region subproblem solver
void doglegStep(const vec &grad, const mat &hess, double delta, vec &p) {
  vec pB;
  bool haveNewton = solve(pB, hess, -grad, solve_opts::no_approx);
  if (haveNewton && norm(pB) <= delta) {
    p = pB;
    return;
  }
  double gBg = as_scalar(grad.t() * hess * grad);
  if (gBg <= 0) {
    // hess isn't positive along -grad (shouldn't normally happen given
    // bfgsHessian's curvature skip rule, but guard against it anyway):
    // fall back to a pure steepest-descent step to the boundary.
    p = -(delta / norm(grad)) * grad;
    return;
  }
  vec pU = -(as_scalar(grad.t() * grad) / gBg) * grad; // Cauchy point
  double normPU = norm(pU);
  if (normPU >= delta) {
    p = (delta / normPU) * pU;
    return;
  }
  if (!haveNewton) {
    // No usable Newton step (hess singular) and the Cauchy point is
    // already inside the region: it's the best we can do.
    p = pU;
    return;
  }
  // Dogleg segment from the Cauchy point to the Newton step:
  // p(s) = pU + s*(pB - pU), s in [0, 1]. Solve ||p(s)|| = delta for s.
  vec diff = pB - pU;
  double a = as_scalar(diff.t() * diff);
  double b = 2 * as_scalar(pU.t() * diff);
  double c = as_scalar(pU.t() * pU) - delta * delta;
  double s = (-b + std::sqrt(b * b - 4 * a * c)) / (2 * a);
  p = pU + s * diff;
}

// 1D steepest-descent trust-region solution: the Cauchy point (the
// unconstrained minimizer of the quadratic model along -grad) if it fits
// inside the region, otherwise the boundary point along -grad. Shared by
// doglegStep's and subspaceStep's fallback paths.
static vec cauchyBoundaryStep(const vec &grad, const mat &hess, double delta) {
  double gBg = as_scalar(grad.t() * hess * grad);
  if (gBg <= 0)
    return -(delta / norm(grad)) * grad;
  vec pU = -(as_scalar(grad.t() * grad) / gBg) * grad;
  double normPU = norm(pU);
  return (normPU <= delta) ? pU : (delta / normPU) * pU;
}

// Subspace trust-region subproblem solver
void subspaceStep(const vec &grad, const mat &hess, double delta, vec &p) {
  double gnorm = norm(grad);
  vec v1 = -grad / gnorm; // steepest-descent direction, normalized

  vec pN;
  bool haveNewton = solve(pN, hess, -grad, solve_opts::no_approx);
  vec v2;
  bool have2D = false;
  if (haveNewton) {
    // Gram-Schmidt: component of the Newton direction orthogonal to v1.
    vec orth = pN - as_scalar(pN.t() * v1) * v1;
    double orthNorm = norm(orth);
    if (orthNorm > 1e-10 * std::max(norm(pN), 1.0)) {
      v2 = orth / orthNorm;
      have2D = true;
    }
  }

  if (!have2D) {
    // No usable second direction (hess singular, or its Newton direction
    // is parallel to the gradient): the 1D steepest-descent subspace is
    // all there is.
    p = cauchyBoundaryStep(grad, hess, delta);
    return;
  }

  // Reduce to the 2D subspace span{v1, v2}: p = V*x, x in R^2. Since v2 is
  // orthogonal to grad (hence to v1) by construction, the reduced
  // gradient is just [-gnorm; 0].
  mat V(grad.n_elem, 2);
  V.col(0) = v1;
  V.col(1) = v2;
  mat Bhat = V.t() * hess * V; // 2x2 symmetric
  vec ghat = {-gnorm, 0.0};

  // Solve min ghat'x + 0.5*x'*Bhat*x s.t. ||x|| <= delta (nearly) exactly
  // (Nocedal & Wright, "Numerical Optimization", section 4.3): work in
  // Bhat's eigenbasis, where x(lambda)_i = -ghatEig_i / (eigval_i +
  // lambda) for a Lagrange multiplier lambda >= max(0, -eigval(0))
  // (eig_sym returns eigenvalues ascending, so eigval(0) is smallest).
  vec eigval;
  mat eigvec;
  eig_sym(eigval, eigvec, Bhat);
  vec ghatEig = eigvec.t() * ghat;

  auto stepAt = [&](double lambda) {
    vec y(2);
    y(0) = -ghatEig(0) / (eigval(0) + lambda);
    y(1) = -ghatEig(1) / (eigval(1) + lambda);
    return y;
  };

  if (eigval(0) > 0) {
    vec y0 = stepAt(0.0);
    if (norm(y0) <= delta) {
      p = V * (eigvec * y0); // unconstrained 2D minimizer already fits
      return;
    }
  }

  double lambdaLow = std::max(0.0, -eigval(0));
  // Hard case: the gradient has (numerically) no component along the
  // minimum-eigenvalue eigenvector, so x(lambda) can't be driven to the
  // boundary norm as lambda -> lambdaLow+ by that component alone --
  // reach the boundary by adding a multiple of that eigenvector directly.
  if (std::abs(ghatEig(0)) < 1e-12 * (std::abs(ghatEig(1)) + gnorm)) {
    vec y = stepAt(lambdaLow + 1e-10);
    double rest = delta * delta - as_scalar(y.t() * y);
    y(0) += std::sqrt(std::max(0.0, rest));
    p = V * (eigvec * y);
    return;
  }

  // Secular equation ||x(lambda)|| = delta is strictly decreasing in
  // lambda for lambda > lambdaLow; bisect for it (only ever 2 terms, so
  // cheap, and more robust here than Newton's method near the lambdaLow
  // singularity).
  double lo = lambdaLow + 1e-10, hi = lo + std::max(1.0, gnorm) / delta;
  while (norm(stepAt(hi)) > delta)
    hi *= 2.0;
  for (int iter = 0; iter < 60 && hi - lo > 1e-14 * std::max(1.0, hi); iter++) {
    double mid = 0.5 * (lo + hi);
    if (norm(stepAt(mid)) > delta)
      lo = mid;
    else
      hi = mid;
  }
  p = V * (eigvec * stepAt(hi));
}

// Trust-region quasi-Newton minimizer
int trustRegion(
    std::function<double(vec &x, void *inputs)> objFun,
    std::function<vec(vec &x, void *inputs, double obj, int &nFuns)> gradFun,
    vec &xNew, void *inputs, double &objNew, vec &gradNew, mat &hess,
    bool verbose, TrustRegionSubproblem subproblem, uvec *constPar,
    const mat &parConstraints) {
  int nx = xNew.n_elem, flag = 0, nOverallFuns, nFuns = 0, nIter = 0;
  double objOld;
  vec gradOld(nx), xOld = xNew, p(nx);

  // See quasiNewton()'s constPar/parConstraints comment; the mechanism is
  // the same, applied to the subproblem's own output step `p` instead of
  // a line-search direction.
  bool constrained = constPar != nullptr && !constPar->is_empty();
  uvec frozen, bounded;
  if (constrained) {
    reassignConcentratedOut(*constPar, parConstraints, xNew);
    frozen = find(*constPar == 1);
    bounded = find(*constPar == 2);
    for (uword idx : bounded) {
      if (xNew(idx) < parConstraints(idx, 0))
        xNew(idx) = parConstraints(idx, 0);
      else if (xNew(idx) > parConstraints(idx, 1))
        xNew(idx) = parConstraints(idx, 1);
    }
  }
  // Same tolerances as quasiNewton's crit (see stopCriteria doc); crit(4)
  // (max function evaluations) and the gradient/objective/parameter
  // tolerances are reused as-is, crit(3) (max iterations) too.
  vec crit(5);
  crit(0) = 1e-8;
  crit(1) = 1e-12;
  crit(2) = 1e-6;
  crit(3) = 1000;
  crit(4) = 20000;

  objNew = objFun(xNew, inputs);
  gradNew = gradFun(xNew, inputs, objNew, nFuns);
  nOverallFuns = nFuns + 1;
  if (constrained)
    gradNew(frozen).fill(0);
  hess.eye(nx, nx);
  double delta = 1.0;
  const double deltaMax = 1e6;
  if (verbose) {
    Rprintf(" Iter FunEval  Objective         Delta\n");
    Rprintf("%5.0i %5.0i %12.5f %12.5f\n", nIter, nOverallFuns, objNew, delta);
  }
  do {
    nIter++;
    // Convergence/budget checks up front, on the current (not yet
    // stepped) point: a trust-region iteration may legitimately reject
    // its trial step and shrink delta without advancing xNew/gradNew at
    // all, so unlike quasiNewton's stopCriteria (which compares old vs
    // new after every iteration), the gradient test here can't wait for
    // "after this iteration" -- an iteration that starts already
    // converged (e.g. the starting point itself) may never accept a step.
    if (mean(abs(gradNew)) < crit(0)) {
      flag = 1;
      break;
    }
    if (nIter > crit(3)) {
      flag = 4;
      break;
    }
    if (nOverallFuns > crit(4)) {
      flag = 5;
      break;
    }
    if (delta < 1e-12) {
      // Trust region has collapsed to numerical noise: stuck, not
      // "objective failed to decrease" the way quasiNewton's flag 6
      // means it (a rejected step here is the normal, expected response
      // to a poor step, not a failure) -- this is what quasiNewton's
      // flag 6 corresponds to for a trust-region search.
      flag = 6;
      break;
    }

    if (subproblem == TrustRegionSubproblem::Subspace)
      subspaceStep(gradNew, hess, delta, p);
    else
      doglegStep(gradNew, hess, delta, p);
    if (constrained)
      // gradNew(frozen) is already 0, but hess's off-diagonal coupling
      // can still make the solved step p nonzero there -- force it, the
      // same reasoning as quasiNewton's d(frozen).fill(0).
      p(frozen).fill(0);

    xOld = xNew;
    gradOld = gradNew;
    objOld = objNew;

    vec xTrial = xOld + p;
    double objTrial = xTrial.is_finite() ? objFun(xTrial, inputs) : datum::nan;
    nOverallFuns += 1;

    // Ratio of actual to model-predicted reduction; dogleg guarantees the
    // model prediction (pred) is non-negative, so a non-positive value
    // here (or a non-finite trial objective) can only mean numerical
    // trouble -- treat it as a bad step.
    double pred =
        -(as_scalar(gradOld.t() * p) + 0.5 * as_scalar(p.t() * hess * p));
    double rho = (pred > 0 && std::isfinite(objTrial))
                     ? (objOld - objTrial) / pred
                     : -1.0;

    double normP = norm(p);
    if (rho < 0.25) {
      delta = 0.25 * normP;
    } else if (rho > 0.75 && normP > 0.99 * delta) {
      delta = std::min(2 * delta, deltaMax);
    }

    if (rho > 1e-4) {
      xNew = xTrial;
      objNew = objTrial;
      if (constrained) {
        // Dynamic reassignment, then clamp constrained (code 2)
        // parameters back into range, before the gradFun call just
        // below, so gradNew (and the bfgsHessian update after it)
        // correspond to the actual, possibly-adjusted xNew rather than
        // the unclamped trial point.
        bool changed = reassignConcentratedOut(*constPar, parConstraints, xNew);
        if (changed) {
          frozen = find(*constPar == 1);
          bounded = find(*constPar == 2);
        }
        for (uword idx : bounded) {
          if (xNew(idx) < parConstraints(idx, 0)) {
            xNew(idx) = parConstraints(idx, 0);
            changed = true;
          } else if (xNew(idx) > parConstraints(idx, 1)) {
            xNew(idx) = parConstraints(idx, 1);
            changed = true;
          }
        }
        if (changed) {
          objNew = objFun(xNew, inputs);
          nOverallFuns += 1;
        }
      }
      gradNew = gradFun(xNew, inputs, objNew, nFuns);
      nOverallFuns += nFuns;
      if (constrained)
        gradNew(frozen).fill(0);
      bfgsHessian(hess, gradNew - gradOld, xNew - xOld, nx, nIter);
      if (std::abs(relChange(objOld, objNew)) < crit(1))
        flag = 2;
      else if (relChange(xOld, xNew) < crit(2))
        flag = 3;
    }

    if (verbose) {
      Rprintf("%5.0i %5.0i %12.5f %12.5f\n", nIter, nOverallFuns, objNew, delta);
    }
  } while (!flag);
  return flag;
}

// One local solve, dispatching to whichever solver globalSearch() was
// asked to use. x is both the starting point (in) and the converged
// point (out).
static void runLocalSolve(
    LocalSolver solver, std::function<double(vec &x, void *inputs)> objFun,
    std::function<vec(vec &x, void *inputs, double obj, int &nFuns)> gradFun,
    void *inputs, vec &x, double &obj, int &flag) {
  vec grad;
  if (solver == LocalSolver::TrustRegion) {
    mat hess;
    flag = trustRegion(objFun, gradFun, x, inputs, obj, grad, hess, false);
  } else {
    mat iHess;
    flag = quasiNewton(objFun, gradFun, x, inputs, obj, grad, iHess, false);
  }
}

// A found local minimum, and the exclusion radius around it: scatter
// points within `radius` of `x` are skipped rather than re-solved from.
// `radius` starts small but grows -- see globalSearch() -- whenever a
// scatter point further away is caught converging to this same minimum
// anyway, evidence its basin of attraction is wider than the initial
// guess.
struct FoundMinimum {
  vec x;
  double radius;
};

// Multi-start global-optimization heuristic
GlobalSearchResult globalSearch(
    std::function<double(vec &x, void *inputs)> objFun,
    std::function<vec(vec &x, void *inputs, double obj, int &nFuns)> gradFun,
    vec x0, const vec &lb, const vec &ub, void *inputs, LocalSolver solver,
    int numTrialPoints, bool verbose) {
  int nx = x0.n_elem;
  // Two converged points closer than this are treated as the same local
  // minimum. Also the starting exclusion radius for each FoundMinimum
  // before any evidence has grown it (see the struct above).
  double basinRadius = 0.01 * norm(ub - lb);
  int maxLocalSolves = std::min(numTrialPoints, 200);

  GlobalSearchResult result;
  result.nTrialPoints = 0;
  result.nLocalSolves = 0;

  // Local solve from the caller's own starting point first.
  vec xBest = x0;
  double objBest;
  int flagBest;
  runLocalSolve(solver, objFun, gradFun, inputs, xBest, objBest, flagBest);
  result.nLocalSolves++;
  std::vector<FoundMinimum> foundMinima;
  foundMinima.push_back({xBest, basinRadius});
  if (verbose)
    Rprintf("local solve %3d (from x0)  obj = %.6g\n", result.nLocalSolves,
           objBest);

  // Stage 1: scatter numTrialPoints points uniformly at random within
  // [lb, ub] and score each with a single objFun call (no local solve
  // yet) -- cheap enough to do for every point, unlike stage 2.
  mat trials(nx, numTrialPoints);
  vec trialObj(numTrialPoints);
  for (int i = 0; i < numTrialPoints; i++) {
    vec xi = lb + (ub - lb) % vec(nx, fill::randu);
    trials.col(i) = xi;
    trialObj(i) = objFun(xi, inputs);
    result.nTrialPoints++;
  }
  uvec order = sort_index(trialObj); // ascending: best (lowest) obj first
  // Merit filter: a raw (un-optimized) scatter score more than this far
  // above the best local minimum found so far is unlikely to local-solve
  // into something better -- skip it without spending a local solve.
  // Scaled to the 10th-90th percentile spread of the scored trial points
  // (not the raw max-min spread, which a handful of extreme corner
  // samples can dominate on a wide bounding box -- e.g. Six-Hump Camel's
  // f ~ x^6/3 growth over [-3,3]x[-2,2] -- making the filter too loose to
  // reject anything; and not a fixed constant or a threshold purely
  // relative to objBest, which degenerates whenever objBest is itself
  // near 0, as it is for every f* = 0 benchmark in examples/), so it
  // self-calibrates to how hard the landscape looks instead of needing
  // per-problem tuning.
  uword p10 = order.n_elem / 10,
        p90 = std::min(order.n_elem - 1, 9 * order.n_elem / 10);
  double meritMargin =
      0.25 * std::max(trialObj(order(p90)) - trialObj(order(p10)), 1e-12);

  // Stage 2: refine the most promising, sufficiently distinct survivors
  // with a full local solve, in order of decreasing merit, until the
  // scatter points are exhausted, the merit filter rejects everything
  // remaining, or the local-solve budget runs out.
  for (uword k = 0; k < order.n_elem && result.nLocalSolves < maxLocalSolves;
       k++) {
    // trialObj(order(k)) is non-decreasing in k and objBest only ever
    // improves, so once one point fails the merit filter every later
    // (raw-score-worse) point fails it too -- break rather than continue.
    // k == 0 (the single best-scoring scatter point) is always exempt: on
    // a mostly-flat landscape with one narrow, much-better region (Ackley
    // is a clean example -- see examples/main.cpp), x0's own local solve
    // can land on a trap that looks deceptively unbeatable against the
    // *sampled* percentile spread, even though the best-scoring scatter
    // point still reliably falls inside that better region. Trying it
    // unconditionally costs at most one extra local solve and guarantees
    // globalSearch never does worse than a plain local solve for want of
    // ever attempting a second one.
    if (k > 0 && trialObj(order(k)) > objBest + meritMargin)
      break;

    vec xi = trials.col(order(k));
    bool tooClose = false;
    for (size_t m = 0; m < foundMinima.size(); m++) {
      if (norm(xi - foundMinima[m].x) < foundMinima[m].radius) {
        tooClose = true;
        break;
      }
    }
    if (tooClose)
      continue;

    vec x = xi;
    double obj;
    int flag;
    runLocalSolve(solver, objFun, gradFun, inputs, x, obj, flag);
    result.nLocalSolves++;
    if (verbose)
      Rprintf("local solve %3d (trial obj %10.4g)  obj = %.6g\n",
             result.nLocalSolves, trialObj(order(k)), obj);

    // If this converged to an already-known minimum, that minimum's
    // basin of attraction evidently reaches at least as far as xi did --
    // grow its exclusion radius to match, so later scatter points out to
    // that same distance get skipped without wasting a local solve on
    // them too. Otherwise it's a genuinely new minimum.
    bool matched = false;
    for (size_t m = 0; m < foundMinima.size(); m++) {
      if (norm(x - foundMinima[m].x) < basinRadius) {
        double distFromStart = norm(xi - foundMinima[m].x);
        if (distFromStart > foundMinima[m].radius)
          foundMinima[m].radius = distFromStart;
        matched = true;
        break;
      }
    }
    if (!matched)
      foundMinima.push_back({x, basinRadius});

    if (obj < objBest) {
      xBest = x;
      objBest = obj;
      flagBest = flag;
    }
  }

  result.x = xBest;
  result.obj = objBest;
  result.flag = flagBest;
  return result;
}

} // namespace qnpp
