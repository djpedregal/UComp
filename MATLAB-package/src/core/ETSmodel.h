// #include <iostream>
// #include <math.h>
// #include <string.h>
// #include <armadillo>
// using namespace arma;
// using namespace std;
// #include "DJPTtools.h"
// #include "stats.h"
// #include "boxcox.h"
// #include "SSpace.h"
// #include "ARMAmodel.h"

#include "qnpp.h"

// Exponential Smoothing models
struct ETSmodel{
    // INPUTS:
    string model,                   // Model definition
           criterion,               // Information criterion for identification
           parConstraints;          // Parameter constraints: none or standard
    int userS,                      // Seasonal period supplied by user
        s,                          // Seasonal period
        h,                          // Forecasting horizon
        nSimul;                     // number of simulations for forecasting interval estimation
    vec y,                          // output data
        arma;                       // arma orders
    rowvec alphaL = {0.0, 1.0};     // limits for alpha parameter supplied by user
    rowvec betaL = {0.0, 1.0};      // limits for beta parameter supplied by user
    rowvec gammaL = {0.0, 1.0};     // limits for gamma parameter supplied by user
    rowvec phiL = {0.8, 0.98};      // limits for phi parameter supplied by user
    mat u;                          // input data
    bool identAll = false,          // Identify all 30 models
         verbose = false,           // intermediate results output
         forIntervals = false,      // Forecasting intervals
         bootstrap = false,         // bootstrap simulation for simulate function
         armaIdent;                 // identify ARMA models
    double lambda = 1.0;            // Box-Cox transformation parameter
    // OUTPUTS:
    string initialModel, error, trend, seasonal,      // Model definition
           estimOk,                 // Estimation optimization text
           compNames = "Error/Fit/Level";     // Components names (error, fit, level, seasonal, slope, exogenous, arma)
    double objFunValue,             // Objective function value
           loge2,
           logr,
           alpha,                   // alpha smoothing parameter
           beta,                    // beta smoothing parameter
           phi = 1.0,               // phi damping trend paramter
           gamma,                   // gamma smoothing parameter
           sigma2,                  // estimated variance
           prop = 0.5;              // proportion of initial condition for alpha
    int flag,                       // estimation optimization flag
        modelType;                  // Model type (0: linear; 1: matrix F; 2: vector F
    uvec missing;                   // missing index supplied initially by user
    vec g,                         // system matrix
        ns,                         // number of states for component (trend, seasonal, arma)
        p0,                         // initial values for parameters (alpha, beta, phi, gamma, states, exogenous)
        p0user,                     // p0 supplied by user
        x0,                         // Initial states
        p,                          // Estimated values for parameters (alpha, beta, phi, gamma, states)
        truep,                      // Estimated true values for parameters (alpha, beta, phi, gamma)
        grad,                       // grad at estimation point
        criteria,                   // Esimation information criteria
        nPar,                       // number of parameters per component (trend, seasonal, initial states, exogenous, ARMA)
        xn,                         // estate estimated at n
        yFor,                       // forecasts for y
        yForV,                      // variance of forecasts
        ar,                         // ar polynomial
        ma;                         // ma polynomial
    rowvec w, d;                    // system matrices
    mat F,                          // system matrix
        limits,                     // Limits for parameters
        comp,                       // Estimated components (error, fit, level, seasonal, slope)
        ySimul;                     // simulated data with simulate()
    bool exact = false,             // Analytical or numerical gradient true/false
         negative,                  // input variable with negative values
         scores = true,             // pass scores or true pars to llikETS and gradETS
         errorExit = false,         // error output
         holtWinters = false;       // too few data for ETS: Holt-Winters, as forecast::ets
    string errorText,               // error messages for R (one per line)
           shortText;               // why there are too few data (an error in TETS)
    vector<string> table;           // output table from evaluate()
};
/**************************
 * Model CLASS ETS
 ***************************/
class ETSclass{
    public:
        ETSmodel inputModel;
        ETSclass(ETSmodel);
        void estim(bool);
        void estimHW(bool);
        void validate();
        void forecast();
        void simulate(uword, vec);
        void ident(bool);
        void components();
};
/****************************************************
// ETS functions declarations
****************************************************/
// Set model (construct ETSmodel)
void setModel(ETSmodel&, string, int);
// Adds an error message (returned to R) and flags the error
void addError(string&, bool&, const string&);
// Check limits for parameters supplied by user
void checkLimits(rowvec&, rowvec&, rowvec&, rowvec&, string, bool&, string&);
// pre-process of user inputs
ETSclass preProcess(vec, mat, string, int, int, bool, string, bool, rowvec, rowvec, rowvec, rowvec, string, bool, bool, int, vec, bool, double);
// post-process of user inputs
void postProcess(ETSmodel&);
// Main function
void ETS(vec, mat, string, int, int, bool, string, bool, rowvec, rowvec, rowvec, rowvec, string, bool, bool, int, vec, bool);
// Limits of smoothing parameters for a given alpha
mat etsLimits(const ETSmodel*, double);
// Smoothing parameters from scores to true values and back, and Jacobian
void transETS(const ETSmodel*, vec&);
void untransETS(const ETSmodel*, vec&);
mat dtransETS(const ETSmodel*, vec);
// System matrices for given p
void etsMatrices(ETSmodel*, vec);
// Loglik computation
double llikETS(vec&, void*);
// Gradient of Loglik
vec gradETS(vec&, void*, double&, int&);
// Parameter variances
void covPar(void*, vector<string>&, mat&);
// Minimizer for ETS (gradient function computes objective value and gradient in one run)
int quasiNewtonETS(std::function <double (vec&, void*)>,
                   std::function <vec (vec&, void*, double&, int&)>,
                   vec&, void*, double&, vec&, mat&, bool, int);
// Estimation shared by ETS and TETS
void estimETS(ETSmodel&, std::function <double (vec&, void*)>,
              std::function <vec (vec&, void*, double&, int&)>, void*,
              std::function <double (ETSmodel&, const vec&, double, int)>, bool);
// Stores the estimated parameters p (smoothing ones as scores) in the model
void etsStore(ETSmodel&, vec);
// Holt-Winters initial states, as forecast::HoltWintersZZ
vec hwStates(const ETSmodel&);
// Holt-Winters fit of a model: least squares with fixed initial states
double hwFit(ETSmodel&, const string&);
// One step of any ETS model in innovations form
void etsPredict(const ETSmodel*, const vec&, double&, double&, vec&, vec&);
// Simulation (or forecast with zero errors) of any ETS model
void etsSimul(const ETSmodel*, vec&, const rowvec&, vec&, const vec&);
// Initialize parameters
void initPar(ETSmodel&);
// Initial states of seasonal models with less than two seasonal cycles
void initStatesShort(const ETSmodel&, vec&);
// Missing values filled in (only to compute initial states)
vec naInterp(const vec&, int);
// Count number of states
//double ETScountStatesTrend(string);
// Basic system matrices
void initEtsMatrices(ETSmodel&);
// Check and divide model into components
void modelDivide(string&, string&, string&, string&, bool&, string&);
// Parameter transformation
void trans(vec&, mat);
// Parameter un transformation
void untrans(vec&, mat);
// Parameter transformation derivatives
vec dtrans(vec&, mat);
// Find all combinations of models to estimate in identification process
void findModels(string, string, string, bool, vector<string>&);
// Number of parameters of a model, counted as forecast::ets does, plus inputs and ARMA terms
int etsNpars(const string&, int, int, int);
// Number of observations (missing values excluded)
uword etsNobs(const ETSmodel&);
// Removes the models with too many parameters for the data
void enoughDataModels(vector<string>&, uword, int, int);
// pretty model name
string prettyModel(string);
/****************************************************
// ETS functions implementations
****************************************************/
// Constructor
ETSclass::ETSclass(ETSmodel input){
    this->inputModel = input;
}
// Set model (construct ETSmodel)
void setModel(ETSmodel& inputModel, string model, int s){
    // Number of states
    // Checking correctness of string model input
    string error, trend, seasonal;
    bool errorExit = inputModel.errorExit;
    // Checking seasonality
    if (s < 2)
        model[model.length() - 1] = 'N';
    // Check model and divide into components
    modelDivide(model, error, trend, seasonal, errorExit, inputModel.errorText);
    // ETSmodel inputModel;
    inputModel.errorExit = errorExit;
    inputModel.model = model;
    inputModel.error = error;
    inputModel.trend = trend;
    inputModel.seasonal = seasonal;
    inputModel.s = s;
    if (inputModel.seasonal == "N")
        inputModel.s = 0;
    if (inputModel.trend[0] != 'M' && inputModel.error != "M" && inputModel.seasonal != "M"){
        inputModel.modelType = 0;
    } else {
        inputModel.modelType = 1;
    }
    inputModel.exact = false;
    if (inputModel.modelType == 0 && inputModel.model != "ANN" && sum(inputModel.arma) == 0)
        inputModel.exact = true;
    if (inputModel.modelType != 0)
        inputModel.arma.fill(0.0);
    inputModel.ns.zeros(3);
    inputModel.prop = 0.5;
    if (!errorExit && error != "?" && trend != "?" && seasonal != "?"){
        inputModel.ns(0) = 1 + (trend != "N");
        inputModel.ns(1) = inputModel.s;
        if (sum(inputModel.arma) > 0)
            inputModel.ns(2) = max(inputModel.arma(0), inputModel.arma(1) + 1);
        initEtsMatrices(inputModel);
        if (!inputModel.holtWinters)    // Holt-Winters sets its own parameters (hwFit)
            initPar(inputModel);
    }
}
// Estimation
void ETSclass::estim(bool verbose){
    // Comparing exact and numerical gradients (do not remove!!)
    if (false){
        int nFuns;
        double objFunValue;
        vec grad0, p = inputModel.p0;
        bool EXACT = inputModel.exact;
        inputModel.exact = true;
        grad0 = gradETS(p, &inputModel, objFunValue, nFuns);
        grad0.t().print("grad 208 exact");
        inputModel.exact = false;
        grad0 = gradETS(p, &inputModel, objFunValue, nFuns);
        grad0.t().print("grad 208 false");
        inputModel.exact = EXACT;
    }
    estimETS(inputModel, llikETS, gradETS, &inputModel,
             [](ETSmodel& m, const vec& p, double obj, int nObs){
                 // As Hyndman et al. (2008)
                 m.sigma2 = exp(m.loge2) / nObs;
                 return -0.5 * (nObs * log(m.sigma2 * nObs) + 2 * m.logr);
             }, verbose);
}
// Estimation shared by ETS and TETS: optimization from m.p0, information criteria and results
// stored in m. data is what objFun and gradFun receive (m itself or the TETSmodel that holds it);
// llikFun gives the log-likelihood at the optimum p with objective obj and nObs observations
void estimETS(ETSmodel& m, std::function <double (vec&, void*)> objFun,
              std::function <vec (vec&, void*, double&, int&)> gradFun, void* data,
              std::function <double (ETSmodel&, const vec&, double, int)> llikFun, bool verbose){
    wall_clock timer;
    timer.tic();
    double objFunValue = 0.0;
    m.loge2 = 0.0;
    m.logr = 0.0;
    vec grad, p = m.p0;
    mat iHess;
    int flag = quasiNewtonETS(objFun, gradFun, p, data, objFunValue, grad, iHess, verbose,
                              m.limits.n_rows);
    // Correction in case of convergence problems
    if (flag > 5)
        objFunValue = objFun(p, data);
    if (isnan(objFunValue))
        m.loge2 = datum::nan;
    // Information criteria
    int nObs = m.y.n_elem - m.missing.n_elem;
    double LLIK = llikFun(m, p, objFunValue, nObs), AIC, BIC, AICc;
    infoCriteria(LLIK, p.n_elem, nObs, AIC, BIC, AICc);
    m.criteria = {LLIK, AIC, BIC, AICc};
    if (!isfinite(objFunValue))
        flag = 0;
    // Convergence message
    const char* flagText[] = {"No convergence!!", "Gradient convergence.", "Function convergence.",
                              "Parameter convergence.", "Maximum number of iterations reached.",
                              "Maximum number of Function evaluations.",
                              "Unable to decrease objective function.",
                              "Objective function returns nan."};
    m.estimOk = string("Q-Newton: ") + flagText[(flag >= 1 && flag <= 7) ? flag : 0] + "\n";
    if (verbose){
        double nSeconds = timer.toc();
        Rprintf("%s", m.estimOk.c_str());
        Rprintf("Elapsed time: %10.5f seconds\n", nSeconds);
    }
    m.objFunValue = objFunValue;
    m.grad = grad;
    m.flag = flag;
    etsStore(m, p);
}
// Stores the estimated parameters p (smoothing ones as scores) in the model: system matrices,
// scores and true values, and each parameter in its field
void etsStore(ETSmodel& m, vec p){
    etsMatrices(&m, p);
    vec paux = p.rows(0, sum(m.nPar.rows(0, 1)) - 1);
    transETS(&m, paux);
    // Storing results in structure
    m.p = p;
    m.truep = paux;
    // Storing parameter values
    vec aux = p.rows(0, m.limits.n_rows - 1);
    vec nParCum = cumsum(m.nPar);
    transETS(&m, aux);
    p.rows(0, m.limits.n_rows - 1) = aux;
    int pos = 1;
    m.alpha = p(0);
    if (m.trend != "N"){
        m.beta = p(1);
        pos++;
    }
    if (m.model.length() > 3){
        m.phi = p(2);
        pos++;
    }
    if (m.seasonal != "N"){
        m.gamma = p(pos);
        pos++;
    }
    m.x0 = p.rows(pos, nParCum(2) - 1);
    if (m.u.n_rows > 0)
        m.d = p.rows(nParCum(2), nParCum(3) - 1).t();
    if (sum(m.arma) > 0){
        if (m.arma(0) > 0){
            m.ar = p.rows(nParCum(3), nParCum(3) + m.arma(0) - 1);
            polyStationary(m.ar);
        }
        if (m.arma(1) > 0){
            m.ma = p.rows(nParCum(3) + m.arma(0), nParCum(3) + sum(m.arma) - 1);
            polyStationary(m.ma);
        }
    }
}
// Holt-Winters for series too short for ETS, as forecast::ets does (HoltWintersZZ). A Holt-Winters
// method is the ETS model with additive errors, fixed initial states and smoothing parameters
// estimated by least squares (alpha, beta = alpha * beta*, gamma), so it uses the ETS recursion.
// Model chosen from the one requested (letters may be '?'):
//   - seasonal requested (A/M) and two seasonal cycles: seasonal method, with trend unless the
//     trend requested is N (additive, or multiplicative if requested);
//   - otherwise, trend requested (A/Ad/M/Md): Holt (no damping);
//   - otherwise, trend N: simple exponential smoothing; trend '?': Holt or simple exponential
//     smoothing, the one with the smaller sum of squares
void ETSclass::estimHW(bool verbose){
    ETSmodel& m = inputModel;
    string T = m.trend, S = m.seasonal, note;
    ETSmodel best;
    double sseBest = datum::inf;
    auto tryModel = [&](const string& model){
        ETSmodel c = m;
        double sse = hwFit(c, model);
        if (sse < sseBest){
            sseBest = sse;
            best = c;
        }
        return std::isfinite(sse);
    };
    bool done = false;
    if (S == "A" || S == "M"){
        string t = (T == "N") ? "N" : ((T[0] == 'M') ? "M" : "A");
        done = tryModel("A" + t + S);
        if (!done)
            note += " Seasonal component could not be estimated.";
    }
    if (!done && T != "N" && T != "?"){
        if (T.length() > 1)
            note += " No damping.";
        done = tryModel((T[0] == 'M') ? "AMN" : "AAN");
        if (!done)
            note += " Trend could not be estimated.";
    }
    if (!done){
        if (T == "?")
            tryModel("AAN");
        tryModel("ANN");
    }
    if (sseBest == datum::inf){     // nothing could be estimated
        addError(m.errorText, m.errorExit, m.shortText);
        return;
    }
    m = best;
    m.estimOk = "Holt-Winters (too few data for ETS): least squares,\n fixed initial states." +
                note + "\n";
    if (verbose)
        Rprintf("%s", m.estimOk.c_str());
}
// Holt-Winters initial states, as forecast::HoltWintersZZ, with missing values filled in by
// naInterp. Non seasonal: level y1 and slope y2 - y1 (y2 / y1 if multiplicative). Seasonal: level
// the mean of the first cycle, slope the change to the mean of the second one per period (as a
// ratio if multiplicative) and seasonal states the first cycle minus (or over) the level
vec hwStates(const ETSmodel& m){
    vec y = m.y;
    if (y.has_nan())
        y = naInterp(y, m.userS);
    char T = m.trend[0], S = m.seasonal[0];
    vec x(m.ns(0) + m.ns(1), fill::zeros);
    if (S == 'N'){
        x(0) = y(0);
        if (T == 'A')
            x(1) = y(1) - y(0);
        else if (T == 'M')
            x(1) = y(1) / y(0);
    } else {
        int s = m.s;
        double l0 = mean(y.head(s)), m2 = mean(y.rows(s, 2 * s - 1));
        x(0) = l0;
        if (T == 'A')
            x(1) = (m2 - l0) / s;
        else if (T == 'M')
            x(1) = pow(m2 / l0, 1.0 / s);
        vec s0 = (S == 'A') ? vec(y.head(s) - l0) : vec(y.head(s) / l0);
        x.rows(m.ns(0), m.ns(0) + s - 1) = reverse(s0);
    }
    return x;
}
// Holt-Winters fit of a model with additive errors and no damping: smoothing parameters by least
// squares (ETS likelihood with additive errors) with the initial states fixed by hwStates. Returns
// the sum of squares (infinite if it cannot be estimated) and leaves the fit in m
double hwFit(ETSmodel& m, const string& model){
    setModel(m, model, m.userS);
    if (m.errorExit || (m.s > 1 && m.y.n_elem < 2 * (uword)m.s) ||
        (m.trend != "N" && m.y.n_elem < 2))
        return datum::inf;
    // Smoothing parameters and their limits (alpha, beta, gamma), as initPar
    m.nPar.zeros(5);
    m.nPar(0) = 1 + (m.trend != "N");
    m.nPar(1) = (m.seasonal != "N");
    m.nPar(2) = sum(m.ns);
    m.limits = m.alphaL;
    if (m.trend != "N")
        m.limits = join_vert(m.limits, m.betaL);
    if (m.seasonal != "N")
        m.limits = join_vert(m.limits, m.gammaL);
    vec x0 = hwStates(m);
    if (!x0.is_finite())
        return datum::inf;
    auto obj = [x0](vec& ps, void* data){
        vec p = join_cols(ps, x0);
        return llikETS(p, data);
    };
    auto grad = [obj](vec& ps, void* data, double& f, int& nFuns){
        f = obj(ps, data);
        vec g(ps.n_elem), inc = differential(ps);
        for (uword i = 0; i < ps.n_elem; i++){
            vec p1 = ps;
            p1(i) += inc(i);
            g(i) = (obj(p1, data) - f) / (p1(i) - ps(i));
        }
        nFuns = ps.n_elem + 1;
        return g;
    };
    // Best of a grid of starting values (alpha, beta* and gamma / (1 - alpha))
    vec ps, pBest;
    double f, fBest = datum::inf;
    for (double a : {0.1, 0.3, 0.5, 0.7, 0.9}){
        for (double b : {0.01, 0.1, 0.5}){
            for (double c : {0.1, 0.5}){
                vec pt = {a};
                if (m.trend != "N")
                    pt = join_cols(pt, vec{b * a});
                if (m.seasonal != "N")
                    pt = join_cols(pt, vec{c * (1 - a)});
                pt(0) = m.limits(0, 0) + a * (m.limits(0, 1) - m.limits(0, 0));
                ps = pt;
                untransETS(&m, ps);
                f = obj(ps, &m);    // log of the sum of squares (-Inf if it is 0)
                if (!std::isnan(f) && f < fBest){
                    fBest = f;
                    pBest = ps;
                }
            }
        }
    }
    if (std::isnan(fBest) || fBest == datum::inf)
        return datum::inf;
    vec g(pBest.n_elem, fill::zeros);
    mat iHess;
    double objValue = fBest;
    int flag = 1;
    ps = pBest;
    if (fBest > -datum::inf)        // a perfect fit (sum of squares 0) needs no optimization
        flag = quasiNewtonETS(obj, grad, ps, &m, objValue, g, iHess, false, ps.n_elem);
    vec p = join_cols(ps, x0);
    objValue = llikETS(p, &m);      // leaves loge2 and the last state (xn) in m
    if (std::isnan(objValue) || objValue == datum::inf)
        return datum::inf;
    m.objFunValue = objValue;
    m.grad = g;
    m.flag = flag;
    etsStore(m, p);
    int nObs = m.y.n_elem - m.missing.n_elem;
    m.sigma2 = exp(m.loge2) / nObs;
    m.criteria = {datum::nan, datum::nan, datum::nan, datum::nan};
    return exp(m.loge2);
}
// Validation
void ETSclass::validate(){
    // First part of table
    char str[70];
    inputModel.table.clear();
    inputModel.table.push_back(" -------------------------------------------------------------\n");
    snprintf(str, 70, " Model: ETS(%s,%s,%s)", inputModel.error.c_str(), inputModel.trend.c_str(), inputModel.seasonal.c_str());
    // Model name
    if (inputModel.u.n_rows == 0 && sum(inputModel.arma) == 0)
        snprintf(str, 70, " Model: ETS(%s,%s,%s)\n", inputModel.error.c_str(), inputModel.trend.c_str(), inputModel.seasonal.c_str());
    if (inputModel.u.n_rows > 0 && sum(inputModel.arma) == 0)
        snprintf(str, 70, " Model: ETS(%s,%s,%s) + exogenous\n", inputModel.error.c_str(), inputModel.trend.c_str(), inputModel.seasonal.c_str());
    else if (inputModel.u.n_rows > 0 && sum(inputModel.arma) > 0){
        string ar = to_string((int)inputModel.arma(0)),
               ma = to_string((int)inputModel.arma(1));
        snprintf(str, 70, " Model: ETS(%s,%s,%s) + exogenous + ARMA(%s,%s)\n",
                inputModel.error.c_str(), inputModel.trend.c_str(), inputModel.seasonal.c_str(), ar.c_str(), ma.c_str());
    } else if (inputModel.u.n_rows == 0 && sum(inputModel.arma) > 0){
        string ar = to_string((int)inputModel.arma(0)),
                ma = to_string((int)inputModel.arma(1));
        snprintf(str, 70, " Model: ETS(%s,%s,%s) + ARMA(%s,%s)\n",
                inputModel.error.c_str(), inputModel.trend.c_str(), inputModel.seasonal.c_str(), ar.c_str(), ma.c_str());
    }
    inputModel.table.push_back(str);
    // Box-Cox lambda
    snprintf(str, 70, " Box-Cox lambda: %3.2f\n", inputModel.lambda);
    inputModel.table.push_back(str);
    // Parameter values
    vector<string> parNames;
    mat tp;
    if (inputModel.holtWinters){
        // Holt-Winters: smoothing parameters only, without standard errors (least squares with
        // fixed initial states)
        tp.set_size(inputModel.truep.n_elem, 4);
        tp.fill(datum::nan);
        tp.col(0) = inputModel.truep;
        tp.col(3) = abs(inputModel.grad);
        parNames.push_back("Alpha");
        if (inputModel.trend != "N")
            parNames.push_back("Beta");
        if (inputModel.seasonal != "N")
            parNames.push_back("Gamma");
    } else if (inputModel.estimOk != "Q-Newton: No convergence!!\n")
        covPar(&inputModel, parNames, tp);
    //inputModel.table.push_back(str);
    inputModel.table.push_back(" " + inputModel.estimOk);
    inputModel.table.push_back("-------------------------------------------------------------\n");
    inputModel.table.push_back("                  Param        S.E.          |T|     |Grad|\n");
    inputModel.table.push_back("-------------------------------------------------------------\n");
    // Table of numbers
    for (unsigned i = 0; i < tp.n_rows; i++){
        if (abs(tp(i, 0)) > 1e-4){
            snprintf(str, 70, "%*s: %12.4f %10.4f %12.4f %10.3e\n", 10, parNames.at(i).c_str(), tp(i, 0), tp(i, 1), tp(i, 2), tp(i, 3));
        } else {
            snprintf(str, 70, "%*s: %12.3e %10.3e %12.4f %10.3e\n", 10, parNames.at(i).c_str(), tp(i, 0), tp(i, 1), tp(i, 2), tp(i, 3));
        }
        inputModel.table.push_back(str);
    }
    inputModel.table.push_back("-------------------------------------------------------------\n");
    // Adding criteria information
    snprintf(str, 70, "  AIC: %12.4f   BIC: %12.4f   AICc: %12.4f\n", inputModel.criteria(1), inputModel.criteria(2), inputModel.criteria(3));
    inputModel.table.push_back(str);
    snprintf(str, 70, "           Log-Likelihood: %12.4f\n", inputModel.criteria(0));
    inputModel.table.push_back(str);
    inputModel.table.push_back("-------------------------------------------------------------\n");
    // Recovering innovations for tests
    components();
    postProcess(inputModel);
    //Second part of table
    inputModel.table.push_back("   Summary statistics:\n");
    inputModel.table.push_back("-------------------------------------------------------------\n");
    uvec auxx = find_finite(inputModel.comp.col(0));
    if (auxx.n_elem < 5){
      inputModel.table.push_back("  All innovations are NaN!!\n");
    } else {
      vec v = inputModel.comp.submat(0, 0, inputModel.y.n_elem - 1, 0);
      outputTable(v, inputModel.table);
    }
    inputModel.table.push_back("-------------------------------------------------------------\n");
}
// Simulate system for forecasts confidence bands estimation
void ETSclass::simulate(uword n, vec x0){
    // Storing variables
    vec Xn = inputModel.xn; //, YFOR = inputModel.yFor;
    int H = inputModel.h;
    bool VAR = inputModel.forIntervals, BOOTSTRAP = inputModel.bootstrap;
    inputModel.xn = x0;
    inputModel.h = n;
    inputModel.forIntervals = false;
    inputModel.bootstrap = true;
    // Simulating
    inputModel.ySimul.set_size(n, inputModel.nSimul);
    for (int i = 0; i < inputModel.nSimul; i++){
        forecast();
        inputModel.ySimul.col(i) = inputModel.yFor;
    }
    inputModel.yFor = mean(inputModel.ySimul, 1);
    inputModel.yForV = var(inputModel.ySimul, 0, 1);
    //Restoring variables
    inputModel.xn = Xn;
    inputModel.h = H;
    //inputModel.yFor = YFOR;
    inputModel.forIntervals = VAR;
    inputModel.bootstrap = BOOTSTRAP;
}
// Error calculation
void ETSclass::forecast(){
    vec x = inputModel.xn, accum(1, fill::ones), a(inputModel.h);
    rowvec fitu(inputModel.h, fill::zeros);
    inputModel.yFor.set_size(inputModel.h);
    inputModel.yForV.set_size(inputModel.h);
    if (isnan(inputModel.objFunValue)){
        inputModel.yFor.fill(datum::nan);
        inputModel.yForV.fill(datum::nan);
        return;
    }
    inputModel.yFor.fill(0.0);
    inputModel.yForV.fill(0.0);
    bool nu = (inputModel.u.n_rows > 0);
    if (nu)
        fitu = inputModel.d * inputModel.u.tail_cols(inputModel.h);
    if (inputModel.bootstrap){
        // Bootstraping noise for simulation
        if (inputModel.comp.n_cols == 0)
            components();
        int aux;
        vec e;
        uvec ind;
        e = inputModel.comp.submat(0, 0, inputModel.y.n_elem - 1, 0);
        e = removeNans(e, aux);
        ind = conv_to<uvec>::from(randi(inputModel.h, distr_param(0, e.n_elem - 1)));
        a = e(ind);
    }
    if (inputModel.bootstrap){
        // Bootstrap simulation of just mean (any model)
        etsSimul(&inputModel, inputModel.yFor, fitu, x, a);
    } else if (inputModel.modelType == 0){  // Linear Class 1 p. 81
        // Normal estimation (no simulation)
        vec Fg = inputModel.g;
        for (int i = 0; i < inputModel.h; i++){
            inputModel.yFor.row(i) = inputModel.w * x + fitu.col(i);
            inputModel.yForV.row(i) = accum;
            x = inputModel.F * x;
            accum += inputModel.w * Fg * Fg.t() * inputModel.w.t();
            Fg = inputModel.F * Fg;
        }
        inputModel.yForV *= inputModel.sigma2;
    } else if (inputModel.error == "M" && inputModel.seasonal != "M" && inputModel.trend[0] != 'M'){
        // Class 2 p. 83
        vec Fg = inputModel.g;
        vec theta(1), cj2(1, fill::ones);
        accum.fill(0);
        for (int i = 0; i < inputModel.h; i++){
            inputModel.yFor.row(i) = inputModel.w * x + fitu.col(i);
            theta = pow(inputModel.yFor.row(i), 2) + inputModel.sigma2 * accum;
            inputModel.yForV.row(i) = (1 + inputModel.sigma2) * theta - pow(inputModel.yFor.row(i), 2);
            x = inputModel.F * x;
            accum += cj2 * theta;
            cj2 = inputModel.w * Fg * Fg.t() * inputModel.w.t();
            Fg = inputModel.F * Fg;
        }
    } else if (inputModel.error == "M" && inputModel.seasonal == "M" && inputModel.trend[0] != 'M'){
        // Class 3 p. 83 approximate formulas for variance
        vec Fg = inputModel.g;
        vec theta(1), cj2(1, fill::ones);
        accum.fill(0);
        double s;
        int ns = sum(inputModel.ns.rows(0, 1)) - 1;
        for (int i = 0; i < inputModel.h; i++){
            s = x(ns);
            if (inputModel.model == "MNM")
                inputModel.yFor(i) = x(0) * s + fitu(i);
            else    // MAM or MAdM
                inputModel.yFor(i) = (x(0) + inputModel.phi * x(1)) * s + fitu(i);
            theta = pow(inputModel.yFor.row(i), 2) + inputModel.sigma2 * accum;
            inputModel.yForV.row(i) = s * s * ((1 + inputModel.sigma2) * pow((1 + inputModel.sigma2 *
                                      pow(inputModel.g(inputModel.nPar(0)), 2)),
                                      fmod(i, inputModel.userS)) * theta - pow(inputModel.yFor.row(i), 2));
            x = inputModel.F * x;
            accum += cj2 * theta;
            cj2 = inputModel.w * Fg * Fg.t() * inputModel.w.t();
            Fg = inputModel.F * Fg;
        }
    } else {
        // Classes 4 and 5: mean with zero errors and variance by simulation
        vec y(inputModel.h);
        a.zeros();
        etsSimul(&inputModel, inputModel.yFor, fitu, x, a);
        if (inputModel.forIntervals){     // Variance
            double sigma = sqrt(inputModel.sigma2);
            for (int i = 0; i < inputModel.nSimul; i++){
                a.randn();
                a *= sigma;
                x = inputModel.xn;
                etsSimul(&inputModel, y, fitu, x, a);
                inputModel.yForV = (i * inputModel.yForV + pow(y - inputModel.yFor, 2)) / (i + 1);
            }
        }
    }
}
/*
// Calculate resids of arma model
void residARMA(vec& y, vec ar, vec ma){
    SSinputs data;
    data.y = y;
    //SSmodel(data);
    ARMAmodel model = ARMAmodel(data, ar.n_elem, ma.n_elem);
    model.filter(0);
    data = model.getInputs();
    y = data.v;
}
*/
// One step of any ETS model in innovations form (Hyndman et al., 2008, tables 2.2 and 2.3):
//     y(t) = mu + u(t) + r * eps(t),     x(t) = Fx + k * r * eps(t)
// Given x = x(t-1) returns the one-step-ahead forecast without inputs (mu), r (1 for additive
// errors, mu for multiplicative ones), the state propagated without error (Fx) and the gains for
// the error in units of y (k). Linear models use the matrices F, g and w; the rest share the
// state equations of table 2.3, written with the error in units of y (r * eps), where the gains
// do not depend on the type of error
void etsPredict(const ETSmodel* m, const vec& x, double& mu, double& r, vec& Fx, vec& k){
    if (m->modelType == 0){
        mu = as_scalar(m->w * x);
        r = 1.0;
        Fx = m->F * x;
        k = m->g;
        return;
    }
    char T = m->trend[0], S = m->seasonal[0];
    double phi = (m->trend.length() > 1) ? m->phi : 1.0,
           l = x(0), lb = l, s = 1.0;
    uword iS = m->ns(0), last = m->ns(0) + m->ns(1) - 1;   // newest and oldest seasonal states
    Fx = x;
    k.zeros(x.n_elem);
    // Trend: lb is the level plus the trend contribution
    if (T == 'A'){
        Fx(1) = phi * x(1);
        lb = l + Fx(1);
    } else if (T == 'M'){
        Fx(1) = pow(x(1), phi);
        lb = l * Fx(1);
    }
    Fx(0) = lb;
    // Seasonal: the oldest state becomes the newest
    mu = lb;
    if (S != 'N'){
        s = x(last);
        if (last > iS)
            Fx.rows(iS + 1, last) = x.rows(iS, last - 1);
        Fx(iS) = s;
        mu = (S == 'A') ? lb + s : lb * s;
    }
    // Gains for the error in units of y
    double sM = (S == 'M') ? s : 1.0;
    k(0) = m->g(0) / sM;
    if (T == 'A')
        k(1) = m->g(1) / sM;
    else if (T == 'M')
        k(1) = m->g(1) / (sM * l);
    if (S == 'A')
        k(iS) = m->g(iS);
    else if (S == 'M')
        k(iS) = m->g(iS) / lb;
    r = (m->error[0] == 'M') ? mu : 1.0;
}
// Simulation of any ETS model from state x with errors a (in units of eps): y = mu + u + r * a.
// With a = 0 it gives the point forecasts. On output x is the last state
void etsSimul(const ETSmodel* m, vec& y, const rowvec& fitu, vec& x, const vec& a){
    double mu, r, e;
    vec Fx, k;
    y.set_size(a.n_elem);
    for (uword t = 0; t < a.n_elem; t++){
        etsPredict(m, x, mu, r, Fx, k);
        e = r * a(t);
        y(t) = mu + fitu(t) + e;
        x = Fx + k * e;
    }
}
// Error calculation
void ETSclass::components(){
    // Estimated components (error, fit, level, seasonal, slope, exogenous, arma)
    // Positioning alpha, beta, gamma and phi
    ETSmodel* m = &inputModel;
    etsMatrices(m, m->p);
    uword n = m->y.n_elem, posSeas = 0;
    bool seas = (m->s > 1), slope = (m->trend != "N"), arma = (sum(m->arma) > 0);
    vec x = m->x0;
    bool nu = (inputModel.u.n_rows > 0);
    mat fitu;
    // Components names
    m->compNames = "Error/Fit/Level";
    char name[15];
    if (m->seasonal != "N")
        m->compNames += "/Seasonal";
    if (m->trend != "N")
        m->compNames += "/Slope";
    if (nu){
        string auxbeta;
        for (int i = 0; i < (int)m->u.n_rows; i++){
                auxbeta = to_string(i + 1);
                snprintf(name, 15, "/Beta(%s)", auxbeta.c_str());
                m->compNames += name;
        }
    }
    if (arma){
        string ar = to_string((int)m->arma(0)),
                ma = to_string((int)m->arma(1));
        snprintf(name, 15, "/ARMA(%s,%s)", ar.c_str(), ma.c_str());
        m->compNames += name;
    }
    // inputs?
    if (nu)
        fitu = repmat(inputModel.d.t(), 1, m->u.n_cols) % inputModel.u;
    else {
        fitu.set_size(1, inputModel.y.n_elem + inputModel.h);
        fitu.fill(0);
    }
    // Initializing
    m->comp.set_size(n + m->h, 3 + seas + slope + m->u.n_rows + arma);
    m->comp.fill(datum::nan);
    m->comp.submat(0, 1, n - 1, 1) = m->y;
    if (seas)
        posSeas = slope + 1;
    double mu, r, e, fu;
    vec Fx, k;
    int ind = m->ns(0) + m->ns(1);
    for (uword t = 0; t < n + m->h; t++){
        etsPredict(m, x, mu, r, Fx, k);
        fu = sum(fitu.col(t));
        e = 0.0;
        if (std::isfinite(m->comp(t, 1))){
            e = m->y(t) - mu - fu;          // error in units of y
            m->comp(t, 0) = e / r;          // eps
        }
        x = Fx + k * e;
        m->comp(t, 1) = mu + fu;
        m->comp(t, 2) = x(0);
        if (seas)
            m->comp(t, 3) = x(posSeas);
        if (slope)
            m->comp(t, 3 + seas) = x(1);
        if (nu)
            m->comp.submat(t, 3 + seas + slope, t, 3 + seas + slope + m->u.n_rows - 1) = fitu.col(t).t();
        if (arma)
            m->comp(t, 3 + seas + slope + m->u.n_rows) = x(ind) - e;
    }
    if (m->missing.n_elem > 0){
        uvec cero(1);
        cero.fill(0);
        m->comp(find_nonfinite(m->y), cero).fill(datum::nan);
    }
}
// Identification
void ETSclass::ident(bool verbose){
    wall_clock timer;
    timer.tic();
    // Finding models
    vector<string> allModels;
    string error, trend, seasonal;
    if (inputModel.error == "?"){
        if (inputModel.negative)
            error = "A";
        else
            error = "A/M";
    } else {
        error = inputModel.error;
    }
    if (inputModel.trend == "?"){
        if (inputModel.negative)
            trend = "N/A/Ad";
        else
            trend = "N/A/Ad/M/Md";
    } else {
        trend = inputModel.trend;
    }
    if (inputModel.seasonal == "?"){
        if (inputModel.negative)
            seasonal = "N/A";
        else
            seasonal = "N/A/M";
    } else {
        seasonal = inputModel.seasonal;
    }
    findModels(error, trend, seasonal, inputModel.identAll, allModels);
    enoughDataModels(allModels, etsNobs(inputModel), inputModel.userS, inputModel.u.n_rows);
    // output if verbose
    if (verbose){
        if (inputModel.missing.n_elem > 0){
            Rprintf("--------------------------------------------------------\n");
            Rprintf("   Identification with %1i missing data.\n", (int)inputModel.missing.n_elem);
        }
        Rprintf("--------------------------------------------------------\n");
        Rprintf("    Model            AIC           BIC          AICc\n");
        Rprintf("--------------------------------------------------------\n");
    }
    // Estimation loop
//    bool ARMAESTIM = inputModel.armaIdent;
//    inputModel.armaIdent = false;
    setModel(inputModel, allModels[0], inputModel.userS);
    ETSclass m1(inputModel);
    m1.estim(false);
    if (verbose){
        Rprintf("  %*s: %13.4f %13.4f %13.4f\n", 8, prettyModel(allModels[0]).c_str(),
                m1.inputModel.criteria(1), m1.inputModel.criteria(2), m1.inputModel.criteria(3));
    }
    inputModel = m1.inputModel;
    uword crit;
    if (inputModel.criterion == "aicc")
        crit = 3;
    else if (inputModel.criterion == "aic")
        crit = 1;
    else
        crit = 2;
    for (uword i = 1; i < allModels.size(); i++){
        setModel(m1.inputModel, allModels[i], inputModel.userS);
        m1.estim(false);
        if (verbose){
            Rprintf("  %*s: %13.4f %13.4f %13.4f\n", 8, prettyModel(allModels[i]).c_str(),
                   m1.inputModel.criteria(1), m1.inputModel.criteria(2), m1.inputModel.criteria(3));
        }
        if (m1.inputModel.criteria[crit] < inputModel.criteria[crit])
            inputModel = m1.inputModel;
    }
    // Testing for ARMA, only linear models (modelType = 0)
    if (inputModel.modelType == 0 && inputModel.armaIdent){
        components();
        vec beta0, orders;
        uword maxAR = max(8, inputModel.s + 2);
        int maxOrder = min(inputModel.s - 1, 5);
        if (maxOrder < 2)
            maxOrder = 5;
        if (inputModel.comp.n_rows > 4 * maxAR)
            selectARMA(inputModel.comp.col(0), maxOrder, maxAR, "bic", orders, beta0);
        if (sum(orders) > 0){
            m1.inputModel = inputModel;
            m1.inputModel.arma = orders;
            setModel(m1.inputModel, m1.inputModel.model, inputModel.userS);
            m1.estim(false);
            if (verbose){
                string modelARMA = '+' + prettyModel(inputModel.model);
                Rprintf(" %*s: %13.4f %13.4f %13.4f\n", 8, modelARMA.c_str(),
                        m1.inputModel.criteria(1), m1.inputModel.criteria(2), m1.inputModel.criteria(3));
            }
            if (m1.inputModel.criteria[crit] < inputModel.criteria[crit])
                inputModel = m1.inputModel;
        }
    }
    if (verbose){
        double nSeconds = timer.toc();
        Rprintf("--------------------------------------------------------\n");
        Rprintf("  Identification time: %10.5f seconds\n", nSeconds);
        Rprintf("--------------------------------------------------------\n");
    }
//    inputModel.armaIdent = ARMAESTIM;
}
// post-process of user inputs
void postProcess(ETSmodel& input){
    input.y.rows(input.missing).fill(datum::nan);
    if (input.comp.n_rows > 0){
        uvec col(1);
        col(0) = 0;
        input.comp(input.missing, col).fill(datum::nan);
    }
}
// Pre-process of user inputs
ETSclass preProcess(vec y, mat u, string model, int s, int h,
                    bool verbose, string criterion, bool identAll,
                    rowvec alphaL, rowvec betaL, rowvec gammaL, rowvec phiL,
                    string parConstraints, bool forIntervals, bool bootstrap,
                    int nSimul, vec arma, bool armaIdent, vec p0, double lambda){
    // y:       otuput data (one time series)
    // u:       input data (excluding constant)
    // model:   string with three or four letters with model for error, trend and seasonal
    // s:       seasonal period
    // h:       forecasting horizon (if inputs it is recalculated as the length differences
    //          between u and y
    // verbose: shows estimation intermediate results
    // criterion: information criterion to use in identification
    // identALL: Whether to estimate all models
    // alphaL:  limits for alpha parameter
    // betaL:   limits for beta parameter
    // gammaL:  limits for gamma parameter
    // phiL:    limits for alphipha parameter
    // parConstraints: Constraints in parameters: none or standard
    // forIntervals: forecast variance calculation
    // nSimul:  number of simulations for bootstrap forecast simulation
    // arma:    ARMA(p, q) orders
    // armaIdent: identification of ARMA models on/off
    // lambda: Box-Cox transformation constant
    //Checking model and y
    uvec finY = find_finite(y);
    bool noData = (finY.n_elem == 0);    // not enough data, reported below
    double vary = noData ? 1.0 : var(y.elem(finY));
    if (vary == 0.0) {
      u.reset();
      model = "ANN";
      s = 1.0;
      verbose = false;
      lambda = 1.0;
    }
    bool negative = false;
    bool errorExit = false;
    string errorText;
    if (model.length() == 0)
        model = "???";
    upper(model);
    if (model.length() > 3)
        model[2] = 'd';
    if (!noData && nanMin(y) <= 0){
        negative = true;
        if (model[0] == 'M')
            addError(errorText, errorExit, "Cannot run model on time series with negative or zero values!!!");
    }
    lower(criterion);
    lower(parConstraints);
    // Checking s
    if (s < 2){
        s = 0;
    }
    // One seasonal cycle or less (missing values included): non seasonal, as forecast::ets
    if (s > 1 && y.n_elem <= (uword)s){
        s = 0;
        model[model.length() - 1] = 'N';
    }
    // Correcting h in case there are inputs
    if (u.n_cols > 0){
        h = u.n_cols - y.n_elem;
        if (h < 0)
            addError(errorText, errorExit, "Inputs should be at least as long as the ouptut!!!");
    }
    // Correcting parameter limits
    checkLimits(alphaL, betaL, gammaL, phiL, parConstraints, errorExit, errorText);
    // Correcting initial parameters
    if (p0.n_elem > 0 && (any(p0 < 0) || any(p0 > 1) || p0(1) > p0(0) || p0(3) > 1 - p0(0)))
        addError(errorText, errorExit, "Initial parameters incorrect, please check!!!\n"
                                       "p0 = (alpha, beta, phi, gamma)\n"
                                       "0 < alpha < 1\n"
                                       "0 <  beta < alpha\n"
                                       "0 <  phi  < 1\n"
                                       "0 < gamma < 1 - alpha");
    // Creating model
    ETSmodel input;
    input.initialModel = input.model;
    input.missing = find_nonfinite(y);
    input.userS = s;
    input.s = s;
    input.h = h;
    input.negative = negative;
    input.identAll = identAll;
    input.alphaL = alphaL;
    input.betaL = betaL;
    input.gammaL = gammaL;
    input.phiL = phiL;
    input.parConstraints = parConstraints;
    input.y = y;
    input.u = u;
    input.verbose = verbose;
    input.forIntervals = forIntervals;
    input.nSimul = nSimul;
    input.bootstrap = bootstrap;
    input.arma = arma;
    input.p0user = p0;
    // Checking lambda
    if (lambda != 9999.9 && abs(lambda) > 1)
        lambda = sign(lambda);
    if (lambda == 9999.9){
        vec periods;
        if (input.s > 1)
            periods = input.s / regspace(1, floor(input.s / 2));
        else {
            periods.resize(1);
            periods(0) = 1.0;
        }
        lambda = testBoxCox(y, periods);
    }
    input.lambda = lambda;
    input.y = BoxCox(input.y, lambda);
    if (armaIdent || model[0] == '?' || model[1] == '?' || model[2] == '?' || model[model.length() - 1] == '?')
        input.arma.fill(0);
//    if (sum(arma > 0))
//        armaIdent = true;
    input.armaIdent = armaIdent;
    input.criterion = criterion;
    // Enough observations (missing ones excluded) for the model given by the user, or for the
    // simplest one (no trend nor seasonal) when identifying, as forecast::ets. Missing values are
    // not interpolated: they stay as NaN and estimation skips them. With too few data
    // Holt-Winters is used instead (estimHW), as forecast::ets, except with inputs or ARMA terms
    if (!errorExit){
        int nObs = input.y.n_elem - input.missing.n_elem;
        bool given = (model.find('?') == string::npos);
        string text;
        if (given && nObs <= etsNpars(model, s, input.u.n_rows, sum(input.arma)) + 4)
            text = "Not enough data to estimate model " + model + "!!!";
        else if (!given && nObs <= etsNpars("ANN", s, input.u.n_rows, 0) + 4)
            text = "Not enough data to estimate any model!!!";
        if (!text.empty()){
            if (nObs > 0 && input.u.n_rows == 0 && sum(input.arma) == 0){
                input.holtWinters = true;
                input.shortText = text;
            } else
                addError(errorText, errorExit, text);
        }
    }
    input.errorExit = errorExit;
    input.errorText = errorText;
    setModel(input, model, s);
    ETSclass m(input);
    return m;
}
// Main function
void ETS(vec y, mat u, string model, int s, int h,
             bool verbose, string criterion, bool identAll,
             rowvec alphaL, rowvec betaL, rowvec gammaL, rowvec phiL,
             string parConstraints, bool forIntervals, bool bootstrap,
             int nSimul, vec arma, bool armaIdent, vec p0, double lambda){
    // y:       otuput data (one time series)
    // u:       input data (excluding constant)
    // model:   string with three or four letters with model for error, trend and seasonal
    // s:       seasonal period
    // h:       forecasting horizon (if inputs it is recalculated as the length differences
    //          between u and y
    // verbose: shows estimation intermediate results
    // criterion: information criterion to use in identification
    // identALL: Whether to estimate all models
    // alphaL:  limits for alpha parameter
    // betaL:   limits for beta parameter
    // gammaL:  limits for gamma parameter
    // phiL:    limits for alphipha parameter
    // parConstraints: Constraints in parameters: none or standard
    // forIntervals: forecast variance calculation
    // nSimul:  number of simulations for bootstrap forecast simulation
    // arma:    ARMA(p, q) orders
    // armaIdent: identification of ARMA models on/off
    // lambda: Box-Cox transformation constant

    ETSmodel input;
    ETSclass m(input);
    m = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
                   parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0, lambda);
    if (m.inputModel.errorExit)
        return;
    // Estimating
    if (m.inputModel.holtWinters){
        m.estimHW(verbose);
        if (m.inputModel.errorExit)
            return;
    } else if (m.inputModel.error == "?" || m.inputModel.trend == "?" || m.inputModel.seasonal == "?" || m.inputModel.armaIdent)
        m.ident(verbose);
    else {
        m.estim(verbose);
    }
    m.validate();
    m.forecast();
    m.components();
    m.simulate(24, m.inputModel.xn);

    postProcess(m.inputModel);
    // Put back missing values /////////////////////////////////////////////
    //m.inputModel.y.rows(m.inputModel.missing).fill(datum::nan);
}
// Check limits for parameters supplied by user
void checkLimits(rowvec& alphaL, rowvec& betaL, rowvec& gammaL, rowvec& phiL, string parConstraints, bool& errorExit, string& errorText){
    // Check whether limits are inside boundaries
    if (alphaL(1) < 0 || alphaL(1) > 1)
        alphaL(1) = 1;
    if (alphaL(0) < 0 || alphaL(0) > 1)
        alphaL(0) = 0;
    if (betaL(1) < 0 || betaL(1) > 1)
        betaL(1) = 1;
    if (betaL(0) < 0 || betaL(0) > 1)
        betaL(0) = 0;
    if (gammaL(1) < 0 || gammaL(1) > 1)
        gammaL(1) = 1;
    if (gammaL(0) < 0 || gammaL(0) > 1)
        gammaL(0) = 0;
    if (phiL(1) < 0 || phiL(1) > 1)
        phiL(1) = 0.98;
    if (phiL(0) < 0 || phiL(0) > 1)
        phiL(0) = 0.8;
    if (parConstraints[0] == 's'){
        // beta < alpha and gamma < 1 - alpha, without widening the user limits
        betaL(1) = std::min(betaL(1), alphaL(1));
        gammaL(1) = std::min(gammaL(1), 1 - alphaL(0));
    }
    // Check insconsistencies
    if (alphaL(0) + 0.02 >= alphaL(1))
        addError(errorText, errorExit, "Wrong limits for alpha parameter!!");
    if (betaL(0) + 0.02 >= betaL(1))
        addError(errorText, errorExit, "Wrong limits for beta parameter!!");
    if (gammaL(0) + 0.02 >= gammaL(1))
        addError(errorText, errorExit, "Wrong limits for gamma parameter!!");
    if (phiL(0) + 0.02 >= phiL(1))
        addError(errorText, errorExit, "Wrong limits for phi parameter!!");
}
// Adds an error message (returned to R, one per line) and flags the error
void addError(string& errorText, bool& errorExit, const string& message){
    if (!errorText.empty())
        errorText += "\n";
    errorText += message;
    errorExit = true;
}
// System matrices for given p
// Limits of the smoothing parameters for a given alpha. With STANDARD constraints the upper
// limits of beta and gamma depend on alpha: beta < min(betaMax, alpha) and
// gamma < min(gammaMax, 1 - alpha). m->limits keeps the fixed limits and is never changed.
mat etsLimits(const ETSmodel* m, double alpha){
    mat limits = m->limits;
    if (m->parConstraints[0] == 's'){
        if (m->nPar(0) > 1)     // beta < alpha
            limits(1, 1) = std::min(limits(1, 1), alpha);
        if (m->nPar(1) > 0)     // gamma < 1 - alpha
            limits(m->nPar(0), 1) = std::min(limits(m->nPar(0), 1), 1 - alpha);
    }
    return limits;
}
// From scores to true smoothing parameters (alpha, beta, phi, gamma)
void transETS(const ETSmodel* m, vec& p){
    vec alpha = p.head(1);
    trans(alpha, m->limits.row(0));
    mat limits = etsLimits(m, alpha(0));
    trans(p, limits);
    // Inadmissible parameters: alpha below the lower limit of beta or gamma
    p.elem(find(limits.col(1) < limits.col(0))).fill(datum::nan);
}
// From true smoothing parameters (alpha, beta, phi, gamma) to scores
void untransETS(const ETSmodel* m, vec& p){
    mat limits = etsLimits(m, p(0));
    untrans(p, limits);
}
// Jacobian of transETS (d true / d score). Beta and gamma also depend on the score of alpha
mat dtransETS(const ETSmodel* m, vec p){
    vec alpha = p.head(1);
    trans(alpha, m->limits.row(0));
    mat limits = etsLimits(m, alpha(0));
    vec sig = exp(p) / (1 + exp(p));
    vec d = dtrans(p, limits);
    mat J = diagmat(d);
    if (m->parConstraints[0] == 's'){
        if (m->nPar(0) > 1 && alpha(0) < m->limits(1, 1))
            J(1, 0) = sig(1) * d(0);
        if (m->nPar(1) > 0 && 1 - alpha(0) < m->limits(m->nPar(0), 1))
            J(m->nPar(0), 0) = -sig(m->nPar(0)) * d(0);
    }
    return J;
}
void etsMatrices(ETSmodel* m, vec p){
    int pari = 0;
    vec aux = p.rows(0, m->limits.n_rows - 1);
    if (m->scores)
        transETS(m, aux);
    p.rows(0, m->limits.n_rows - 1) = aux;
    // Allocating trend parameters
    int nPar = m->nPar(0);
    if (m->model.length() > 3){
        nPar--;
    }
    if (m->nPar(0) > 0){
        m->g.rows(pari, pari + nPar - 1) = p.rows(pari, pari + nPar - 1);
        pari += nPar;
    }
    // Ad or Md trend
    if (m->nPar(0) > 2){
        m->phi = p(2);
        pari++;
        if (m->modelType < 2){
            m->F(0, 1) = p(2);
            m->F(1, 1) = p(2);
            m->w(1) = p(2);
        }
    }
    // Seasonal parameters
    if (m->nPar(1) > 0){
        m->g(nPar) = p(pari);
        pari++;
    }
    // Initial states
    int ns = m->F.n_cols; //ns(0) + m->ns(1);
    //m->p0.rows(pari, pari + ns - 1) = p.rows(pari, pari + ns - 1);
    m->x0 = p.rows(pari, pari + ns - 1);
    pari += ns;
    // Exogenous parameters
    if (m->u.n_rows > 0){
        m->d = p.rows(pari, pari + m->u.n_rows - 1).t();
        pari += m->u.n_rows;
    }
    // ARMA parameters
    if (m->modelType == 0 && sum(m->arma) > 0){
        vec aux, arPoly(m->ns(2), fill::zeros), maPoly(m->ns(2), fill::zeros);
        maPoly(0) = 1.0;
        if (m->arma(0) > 0){  // AR model
            aux = p.rows(pari, pari + m->arma(0) - 1);
            if (m->scores)
                polyStationary(aux);
            arPoly.rows(0, m->arma(0) - 1) = aux;
        }
        if (m->arma(1) > 0){    // MA model
            aux = p.rows(pari + m->arma(0), pari + m->arma(0) + m->arma(1) - 1);
            if (m->scores)
                polyStationary(aux);
            maPoly.rows(1, m->arma(1)) = aux;
        }
        mat F(m->ns(2), m->ns(2), fill::zeros);
        if (m->ns(2) > 1)
            F.diag(1).ones();
        F.col(0) = -arPoly;
        int ind1 = m->ns(0) + m->ns(1), ind2 = m->F.n_cols - 1;
        m->F.submat(ind1, ind1, ind2, ind2) = F;
        rowvec rowF = m->F.submat(ind1, ind1, ind1, ind2);
        m->F.submat(0, ind1, 0, ind2) = rowF * m->g(0);
        if (m->trend != "N")
            m->F.submat(1, ind1, 1, ind2) = rowF * m->g(1);
        if (m->seasonal != "N")
            m->F.submat(m->ns(0), ind1, m->ns(0), ind2) = rowF * m->g(m->ns(0));
        // g matrix
        m->g.rows(ind1, ind2) = maPoly;
        // w matrix
        m->w.cols(ind1, ind2) = rowF;
    }
}
// Loglik computation
double llikETS(vec& p, void* opt_data){
    // Converting void* to ETSmodel*
    ETSmodel* m = (ETSmodel*)opt_data;
    // Positioning alpha, beta, gamma and phi
    etsMatrices(m, p);
    int n = m->y.n_elem, nObs = 0;
    vec x = m->x0, Fx, k;
    double obj = 0.0, mu, r, e, logr = 0.0;
    rowvec fitu(m->y.n_elem + m->h);
    bool nu = (m->u.n_rows > 0);
    if (nu)
        fitu = m->d * m->u;
    else
        fitu.fill(0.0);
    // Missing observations do not contribute and the state is propagated without correction
    for (int t = 0; t < n; t++){
        etsPredict(m, x, mu, r, Fx, k);
        if (isfinite(m->y(t))){
            e = m->y(t) - mu - fitu(t);     // error in units of y
            x = Fx + k * e;
            e /= r;                         // eps
            obj += e * e;
            logr += log(abs(r));
            nObs++;
        } else {
            x = Fx;
        }
    }
    double lobj = log(obj);
    if (m->error == "M"){
        obj = lobj + 2 * logr / nObs;
        if (!isnan(obj)){
            m->loge2 = lobj;
            m->logr = logr;
        }
    } else {
        obj = lobj;
        if (!isnan(obj)){
            m->loge2 = obj;
            m->logr = 0;
        }
    }
    if (!x.has_nan())
        m->xn = x;
    return obj;
}
// Gradient of Loglik
vec gradETS(vec& p, void* opt_data, double& obj, int& nFuns){
    // Converting void* to ETSmodel*
    ETSmodel* m = (ETSmodel*)opt_data;
    // Positioning alpha, beta, gamma and phi
    etsMatrices(m, p);
    obj = 0.0;
    int nPar = sum(m->nPar);
    nFuns = 0;
    vec grad(nPar, fill::zeros);
    if (m->exact){
        // Exact gradient
        rowvec gradr = grad.t();
        int n = m->y.n_elem,
            ns = sum(m->ns),
            nParG = m->nPar(0) + m->nPar(1);
        vec e(1),
            x = m->x0;
        rowvec fitu(m->y.n_elem + m->h),
               dw(ns, fill::zeros),
               de(nPar, fill::zeros),
               de_x(ns, fill::zeros);
        bool nu = (m->u.n_rows > 0),
             Ad = false;
        if (m->model.length() > 3)
            Ad = true;
        if (nu)
            fitu = m->d * m->u;
        else
            fitu.fill(0.0);
        mat dg(ns, nParG, fill::zeros),
            dx(m->x0.n_elem, nParG, fill::zeros),
            dF(ns, ns, fill::zeros);
        de_x = -m->w;
        mat J = dtransETS(m, p.rows(0, nParG - 1));
        vec aux2 = J.diag();
        // beta and gamma depend on the score of alpha through their upper limits
        if (m->trend != "N")
            dg(1, 0) = J(1, 0);
        if (m->seasonal != "N")
            dg(m->nPar(0) - Ad, 0) = J(m->nPar(0), 0);
        if (Ad){   // Ad trend
            dw(1) = aux2(2);
            dF(0, 1) = aux2(2);
            dF(1, 1) = aux2(2);
            if (m->seasonal != "N")
                dg(2, 3) = aux2(3);
            aux2(2) = 0.0;
        } else {
            if (m->seasonal != "N")
                dg(m->ns(0), m->ns(0)) = aux2(m->ns(0));
        }
        dg(0, 0) = aux2(0);
        if (m->trend != "N")
            dg(1, 1) = aux2(1);
        //dg.rows(0, nParG - 1) = diagmat(aux2);
        mat F_gw = m->F - m->g * m->w;
        // Derivative of e(t) with respect to the initial states: -w * D, with D the product of
        // the transition matrices up to t (F - g * w if observed, F if missing). Without missing
        // values all of them are F - g * w and de_x is updated directly
        bool miss = m->y.has_nan();
        mat D;
        if (miss)
            D.eye(ns, ns);
        for (int t = 0; t < n; t++){
            if (isfinite(m->y(t))){
                e = m->y.row(t) - m->w * x - fitu.col(t);
                de.cols(0, nParG - 1) = -m->w * dx;
                if(Ad)      //Ad trend
                    de.col(2) -= dw * x;
                dx = m->F * dx + dg * e(0) + m->g * de.cols(0, nParG - 1);
                if (Ad)    // Ad trend
                    dx.col(2) += dF * x;
                de.cols(nPar - ns - m->u.n_rows, nPar - m->u.n_rows - 1) = de_x;
                if (nu)
                    de.cols(nPar - m->u.n_rows, nPar - 1) = -m->u.col(t).t();
                gradr +=  e * de;
                if (miss){
                    D = F_gw * D;
                    de_x = -m->w * D;
                } else {
                    de_x *= F_gw;
                }
                x = m->F * x + m->g * e;
                obj += e(0) * e(0);
            } else {
                // Missing: states and their derivatives propagated without correction
                dx = m->F * dx;
                if (Ad)
                    dx.col(2) += dF * x;
                D = m->F * D;
                de_x = -m->w * D;
                x = m->F * x;
            }
        }
        grad = 2 * gradr.t() / obj;
        obj = log(obj);
        if (!isnan(obj))
            m->loge2 = obj;
        nFuns++;
        m->xn = x;
    } else {
        // Numerical gradient: forward differences with steps relative to each parameter
        vec p0, F1 = p, inc = differential(p);
        obj = llikETS(p, opt_data);
        for (int i = 0; i < nPar; i++){
            p0 = p;
            p0(i) += inc(i);
            inc(i) = p0(i) - p(i);      // step actually taken after rounding
            F1(i) = llikETS(p0, opt_data);
        }
        grad = (F1 - obj) / inc;
        nFuns += nPar + 1;
    }
    m->grad = grad;
    return grad;
}
// Parameter variances
void covPar(void* optData, vector<string>& parNames, mat& tablePar){
    ETSmodel* m = (ETSmodel*)optData;
    uword nPar = m->p.n_elem;
    vec grad(nPar), p = m->p, p0 = p, inc(nPar);
    mat Hess(nPar, nPar);
    vec grad0 = m->grad;
    char name[9];
    inc.fill(1e-5);
    double llikValue2 = 0, llikValue0;
    // True parameters
    uword pos = 1;
    p(0) = m->alpha;
    snprintf(name, 9, "Alpha");
    parNames.push_back(name);
    if (m->trend != "N"){
        p(1) = m->beta;
        snprintf(name, 9, "Beta");
        parNames.push_back(name);
        pos++;
    }
    if (m->model.length() > 3){
        p(2) = m->phi;
        snprintf(name, 9, "Phi");
        parNames.push_back(name);
        pos++;
    }
    if (m->s > 1){
        p(pos) = m->gamma;
        snprintf(name, 9, "Gamma");
        parNames.push_back(name);
        pos += m->ns(0) + m->ns(1) + m->ns(2) + 1;
    }
    int count;
    vec aux;
    if (m->u.n_rows > 0){
        string auxbeta;
        pos += m->u.n_rows;
        for (count = 0; count < (int)m->u.n_rows; count++){
                auxbeta = to_string(count + 1);
                snprintf(name, 9, "Beta(%s)", auxbeta.c_str());
                parNames.push_back(name);
        }
        // pos += m->u.n_rows;
        // for (count = 0; count < (int)m->u.n_rows; count++){
        //     snprintf(name, 9, "Beta(%d)", count + 1);
        //     parNames.push_back(name);
        // }
    }
    if (m->ar.n_elem > 0){
        aux = p.rows(pos, pos + m->ar.n_elem - 1);
        polyStationary(aux);
        p.rows(pos, pos + m->ar.n_elem - 1) = aux;
        pos += m->ar.n_elem;
        string auxar;
        for (count = 0; count < (int)m->ar.n_elem; count++){
                auxar = to_string(count + 1);
                snprintf(name, 9, "AR(%s)", auxar.c_str());
                parNames.push_back(name);
        }
        // pos += m->ar.n_elem;
        // for (count = 0; count < (int)m->ar.n_elem; count++){
        //     snprintf(name, 9, "AR(%d)", count + 1);
        //     parNames.push_back(name);
        // }
    }
    if (m->ma.n_elem > 0){
        aux = p.rows(pos, pos + m->ma.n_elem - 1);
        polyStationary(aux);
        p.rows(pos, pos + m->ma.n_elem - 1) = aux;
        // for (count = 0; count < (int)m->ma.n_elem; count++){
        //   snprintf(name, 9, "MA(%d)", count + 1);
        //   parNames.push_back(name);
        // }
        string auxma;
        for (count = 0; count < (int)m->ma.n_elem; count++){
            auxma = to_string(count + 1);
            snprintf(name, 9, "MA(%s)", auxma.c_str());
            parNames.push_back(name);
        }
    }
    p0 = p;
    // rest
    m->scores = false;
    llikValue0 = llikETS(p0, m);
    Hess.fill(0);
    for (uword i = 0; i < nPar; i++){
        p0 = p;
        p0.row(i) += inc(i);
        grad0(i) = llikETS(p0, m);
    }
    for (uword i = 0; i < nPar; i++){
        for (uword j = i; j < nPar; j++){
            p0 = p;
            p0.row(i) += inc(i);
            p0.row(j) += inc(j);
            llikValue2 = llikETS(p0, m);
            Hess(i, j) = as_scalar((llikValue2 - grad0.row(i) - grad0.row(j) + llikValue0)
                                   / inc(i) / inc(j));
        }
    }
    if (nPar > 1){
        Hess = Hess + trimatu(Hess, 1).t();
    }
    // Parameters avoiding initial states
    uvec ind = regspace<uvec>(0, m->nPar(0) + m->nPar(1) - 1);
    if (m->u.n_rows > 0 || sum(m->arma) > 0){
        ind = join_vert(ind, regspace<uvec>(sum(m->nPar.rows(0, 2)), p.n_elem - 1));
    }
    Hess *= (m->y.n_elem - m->missing.n_elem) * 0.5;     // observations, without missing ones
    Hess = pinv(Hess);
    vec diagH = Hess.diag();
    diagH = diagH(ind);
    m->scores = true;
    tablePar.set_size(ind.n_elem, 4);
    tablePar.col(0) = p(ind);
    tablePar.col(1) = sqrt(abs(diagH));
    tablePar.col(2) = tablePar.col(0) / tablePar.col(1);
    tablePar.col(3) = abs(m->grad(ind));
    if (max(tablePar.col(3)) < 1e-8)
        m->estimOk = "Q-Newton: Gradient convergence.\n";
}
// Minimizer for ETS and TETS: qnpp quasi-Newton (BFGS, backtracking line search),
// with the first nparConst parameters kept within [-100, 100]
int quasiNewtonETS(std::function <double (vec& x, void* inputs)> objFun,
                   std::function <vec (vec& x, void* inputs, double& obj, int& nFuns)> gradFun,
                   vec& xNew, void* inputs, double& objNew, vec& gradNew, mat& iHess, bool verbose,
                   int nparConst){
  // ETS gradients recompute the objective themselves; qnpp passes it by value
  auto grad = [gradFun](vec& x, void* in, double obj, int& nFuns){
    return gradFun(x, in, obj, nFuns);
  };
  uvec constPar(xNew.n_elem, fill::zeros);
  mat parConstraints(xNew.n_elem, 2, fill::zeros);
  if (nparConst > 0){
    constPar.head(nparConst).fill(2);
    parConstraints.col(0).head(nparConst).fill(-100);
    parConstraints.col(1).head(nparConst).fill(100);
  }
  return qnpp::quasiNewton(objFun, grad, xNew, inputs, objNew, gradNew, iHess, verbose,
                           qnpp::LineSearchMethod::Backtracking, &constPar, parConstraints);
}
// Missing values filled in as forecast::na.interp, used only to compute initial states: linear
// interpolation (constant beyond the first and last observations) for non seasonal series or
// with 2s observations at most; otherwise a regression on Fourier terms (min(s/2, 5) harmonics)
// and a polynomial trend (degree n/10, between 1 and 6), back to linear interpolation if the
// filled values go beyond the range of the data by more than half of it. This is the first stage
// of na.interp; its final robust MSTL step is left out
vec naInterp(const vec& y, int s){
    uvec obs = find_finite(y), miss = find_nonfinite(y);
    if (miss.n_elem == 0 || obs.n_elem == 0)
        return y;
    uword n = y.n_elem, first = obs(0), last = obs(obs.n_elem - 1);
    vec t = regspace(0, n - 1), yLin = y;
    if (obs.n_elem > 1){
        vec yi;
        interp1(conv_to<vec>::from(obs), y(obs), t, yi, "linear", datum::nan);
        yLin = yi;
    }
    yLin.rows(0, first).fill(y(first));
    yLin.rows(last, n - 1).fill(y(last));
    if (s <= 1 || obs.n_elem <= 2 * (uword)s)
        return yLin;
    int K = std::min(s / 2, 5), degree = std::min(std::max((int)n / 10, 1), 6);
    vec tt = t + 1, ts = (t - mean(t)) / stddev(t);
    mat X = ones(n, 1);
    for (int k = 1; k <= K; k++){
        X = join_horiz(X, cos(2 * datum::pi * k * tt / s));
        if (2 * k != s)
            X = join_horiz(X, sin(2 * datum::pi * k * tt / s));
    }
    for (int d = 1; d <= degree; d++)
        X = join_horiz(X, pow(ts, d));
    if (obs.n_elem <= X.n_cols)
        return yLin;
    vec beta, stdBeta, eOut, yReg = y;
    double BIC, AIC, AICc;
    regress(y(obs), X.rows(obs), beta, stdBeta, eOut, BIC, AIC, AICc);
    yReg(miss) = X.rows(miss) * beta;
    double lo = min(y(obs)), hi = max(y(obs)), range = hi - lo;
    if (!yReg.is_finite() || any(yReg(miss) > hi + 0.5 * range) || any(yReg(miss) < lo - 0.5 * range))
        return yLin;
    return yReg;
}
// Initial states of seasonal models with less than two seasonal cycles, as forecast::initstate
// does with less than three: a regression of y on a linear trend and the first harmonic gives the
// trend line; the seasonal states are the deviations of the first cycle from that line, and the
// level and slope come from the line itself (the seasonally adjusted series). Missing values are
// left out of the regression and give neutral seasonal states
void initStatesShort(const ETSmodel& m, vec& p0s){
    uword n = m.y.n_elem, s = m.s, nS = m.ns(0);
    bool mult = (m.seasonal == "M");
    uvec ind = find_finite(m.y);
    vec seas(s);
    seas.fill(mult ? 1.0 : 0.0);
    double b0 = m.y(ind(0)), b1 = 0.0;
    uword nReg = (s > 2) ? 4 : 3;      // with s = 2 the sine of the first harmonic is zero
    if (ind.n_elem > nReg){
        vec t = conv_to<vec>::from(ind) + 1, beta, stdBeta, eOut;
        double BIC, AIC, AICc;
        mat X = join_horiz(ones(ind.n_elem), t, cos(2 * datum::pi * t / s));
        if (s > 2)
            X = join_horiz(X, sin(2 * datum::pi * t / s));
        regress(m.y(ind), X, beta, stdBeta, eOut, BIC, AIC, AICc);
        b0 = beta(0);
        b1 = beta(1);
        for (uword i = 0; i < std::min(n, s); i++){
            if (!std::isfinite(m.y(i)))
                continue;
            double trend = b0 + b1 * (i + 1);
            seas(i) = mult ? std::max(m.y(i) / trend, 0.01) : m.y(i) - trend;
        }
    }
    p0s.rows(nS, nS + s - 1) = reverse(seas);
    // Level and slope
    if (m.trend == "N"){
        double maxn = std::min(std::max(10.0, 2.0 * s), (double)n);
        p0s(0) = b0 + b1 * (maxn + 1) / 2;      // mean of the first maxn values of the line
    } else if (m.trend[0] == 'A'){
        if (std::abs(b0 + b1) < 1e-8){
            b0 *= 1 + 0.001;
            b1 *= 1 - 0.001;
        }
        p0s(0) = b0;
        p0s(1) = b1;
    } else {
        double l1 = b0 + b1, l0, growth;
        if (std::abs(l1) < 1e-8)
            l1 = 1e-7;
        growth = (b0 + 2 * b1) / l1;
        if (std::abs(growth) > 1e10)
            growth = sign(growth) * 1e10;
        l0 = l1 / growth;
        if (l0 < 1e-8 || growth < 1e-8){
            l0 = std::max(b0 + b1, 0.001);
            growth = std::max((b0 + 2 * b1) / (b0 + b1), 0.001);
        }
        p0s(0) = l0;
        p0s(1) = growth;
    }
}
// Initialize parameters
void initPar(ETSmodel& m){
    m.nPar.zeros(5);
    vec p0(4);
    bool noUser = true;
    if (m.p0user.n_elem > 0){
        noUser = false;
        p0 = m.p0user;
    }
    if (true){    // Old initial conditions
            if (noUser)
                p0(0) = m.prop * m.alphaL(0) + (1 - m.prop) * m.alphaL(1);
            //if (m.model == "AMA" || m.model == "AMM" || m.model == "MMA")
            //    p0(0) = 0.1 * m.alphaL(0) + 0.9 * m.alphaL(1);
            //else
            //    p0(0) = sum(m.alphaL) / 2;
            // Limits for parameters
            m.limits.ones(4, 2);
            m.limits.row(0) = m.alphaL;
            // Calculating number of parameters
            m.nPar(0) = 2;
            if (m.trend[0] == 'N'){
                m.nPar(0) = 1;
            } else {
                m.limits.row(1) = m.betaL;
                if (noUser){
                    //p0(1) = m.betaL(0) + 0.01;
                    //p0(1) = 0.9 * m.betaL(0) + 0.1 * m.betaL(1);
                    p0(1) = 0.6 * m.betaL(0) + 0.4 * p0(0);
                }
            }
            if (m.model.length() > 3){
                m.nPar(0) = 3;
                m.limits.row(2) = m.phiL;
                if (noUser){
                    p0(2) = m.phiL(1) - 0.01;
                    //p0(2) = 0.1 * m.phiL(0) + 0.9 * m.phiL(1);
                }
            }
            if (m.seasonal != "N"){
                m.nPar(1) = 1;
                m.limits.row(m.nPar(0)) = m.gammaL;
                if (noUser){
                    //p0(m.nPar(0)) = m.gammaL(0) + 0.01;
                    //p0(m.nPar(0)) = 1 - p0(0) + 0.001;
                    p0(m.nPar(0)) = 0.1 * m.gammaL(0) + 0.9 * (1 - p0(0));
                } else {
                    p0(m.nPar(0)) = m.p0user(3);
                    //p0(m.nPar(0)) = 0.9 * m.gammaL(0) + 0.1 * m.gammaL(1);
                }
            }
    } else {   // Hyndman initial conditions
        double aux = max(m.s, 1);
        p0(0) = m.alphaL(0) + m.prop * (m.alphaL(1) - m.alphaL(0)) / aux;
        // Limits for parameters
        m.limits.ones(4, 2);
        m.limits.row(0) = m.alphaL;
        // Calculating number of parameters
        m.nPar(0) = 2;
        if (m.trend[0] == 'N'){
            m.nPar(0) = 1;
        } else {
            m.betaL(1) = min(m.betaL(1), p0(0));
            m.limits.row(1) = m.betaL;
            p0(1) = m.betaL(0) + 0.1 * (m.betaL(1) - m.betaL(0));
        }
        if (m.model.length() > 3){
            m.nPar(0) = 3;
            m.limits.row(2) = m.phiL;
            p0(2) = m.phiL(0) + 0.99 * (m.phiL(1) - m.phiL(0));
        }
        if (m.seasonal != "N"){
            m.nPar(1) = 1;
            m.gammaL(1) = min(m.gammaL(1), 1 - p0(0));
            m.limits.row(m.nPar(0)) = m.gammaL;
            p0(m.nPar(0)) = m.gammaL(0) + 0.05 * (m.gammaL(1) - m.gammaL(0));
        }
    }
    m.limits = m.limits.rows(0, sum(m.nPar) - 1);
    p0 = p0.rows(0, sum(m.nPar.rows(0, 1)) - 1);
    // User values: moved just inside their limits (alpha first, the rest with the limits
    // that alpha implies) and converted to scores, as the candidates below
    if (!noUser){
        auto inside = [](double x, double lo, double hi){
            double eps = 1e-4 * (hi - lo);
            return std::min(std::max(x, lo + eps), hi - eps);
        };
        p0(0) = inside(p0(0), m.limits(0, 0), m.limits(0, 1));
        mat limits = etsLimits(&m, p0(0));
        for (uword i = 1; i < p0.n_elem; i++)
            p0(i) = inside(p0(i), limits(i, 0), limits(i, 1));
        untransETS(&m, p0);
    }
    // Adding initial states, computed with missing values filled in (y is restored below)
    vec yObs = m.y;
    if (m.y.has_nan())
        m.y = naInterp(m.y, m.userS);
    m.nPar(2) = sum(m.ns);
    vec p0s(sum(m.ns), fill::zeros);
    if (m.s > 1 && m.y.n_elem < 2 * (uword)m.s){    // less than two seasonal cycles
        initStatesShort(m, p0s);
    } else if (m.y.n_elem < 10 || m.y.n_elem < 4 * (uword)m.s || m.y.rows(0, 9).has_nan()){     // My initial conditions
       if (m.ns(0) > 0){
            // Trend
            p0s.row(0) = m.y(0);
        }
        if (m.ns(0) > 1 && m.s < 2){
            if (m.trend[0] == 'A')
                p0s.row(1) = m.y(1) - m.y(0);
            else
                p0s.row(1) = 1 + (m.y(1) - m.y(0)) / m.y(0);
        }
        if (m.s > 1){
            vec aux1, aux2, aux3;
            float m1, m2;
            aux1 = m.y.rows(0, m.s - 1);
            aux2 = m.y.rows(m.s, 2 * m.s - 1);
            m1 = nanMean(aux1);
            m2 = nanMean(aux2);
            if (m.ns(0) > 1){   // slope initial
                if (m.trend[0] == 'A')
                    p0s.row(1) = m2 - m1;
                else
                    p0s.row(1) = 1 + (m2 - m1) / m1;
            }
            // Seasonal (neutral values where missing data give non finite states)
            if (m.seasonal == "M"){
                aux3 = (aux1 / m1 + aux2 / m2) / 2;
                p0s.rows(m.ns(0), m.ns(0) + m.ns(1) - 1) = reverse(aux3);
                p0s.elem(find_nonfinite(p0s)).ones();
            } else {
                aux3 = (aux1 - m1 + aux2 - m2) / 2;
                p0s.rows(m.ns(0), m.ns(0) + m.ns(1) - 1) = reverse(aux3);
                p0s.elem(find_nonfinite(p0s)).zeros();
            }
        }
    } else {    // Hyndman's initial conditions
        vec seasAdj = m.y.rows(0, 9);
        if (m.s> 1){
            // Seasonal (normalization needed)
            vec movPar(m.s * 2), aux1;
            int n = min((int)m.y.n_elem / m.s * m.s, 20 * m.s) - 1 - m.s;
            movPar.fill(1 / ((double)m.s * 2));
            aux1 = conv(m.y, movPar);   // Moving average
            mat aux;
            if (m.seasonal == "A")  // seasonal
                aux = m.y.rows(m.s, n) - aux1.rows(m.s * 2, n + m.s);
            else
                aux = m.y.rows(m.s, n) / aux1.rows(m.s * 2, n + m.s);
            aux.reshape(m.s, aux.n_elem / m.s);
            aux = aux.t();
            rowvec factors = reverse(nanMean(aux));   // seasonal factors
            p0s.rows(m.ns(0), m.ns(0) + m.ns(1) - 1) = factors.t();
            p0s.elem(find_nonfinite(p0s)).ones();
            mat seas = repmat(factors.t(), ceil(10 / (double)m.s), 1);
            if (m.seasonal == "A")
                seasAdj -= seas.rows(0, 9);
            else
                seasAdj /= seas.rows(0, 9);
        }
        // Trend
        mat X = join_horiz(ones(10, 1), regspace(1, 10));
        vec beta, stdBeta, eOut;
        double BIC, AIC, AICc;
        regress(seasAdj, X, beta, stdBeta, eOut, BIC, AIC, AICc);
        p0s.row(0) = beta(0);
        // Slope
        if (m.ns(0) > 1){
             if (m.trend[0] == 'A')
                 p0s.row(1) = beta(1);
             else
                 p0s.row(1) = 1 + beta(1) / beta(0);
        }
        uvec ind = find_finite(m.y);
        // case annual or sign of initial trend different to data
        if (m.s < 2 || sign(m.y(ind(0))) != sign(beta(0))){
            p0s(0) = m.y(ind(0));
            if (m.ns(0) > 1){
                double lag = ind(1) - ind(0);
                if (m.trend[0] == 'A')
                    p0s.row(1) = (m.y(ind(1)) - m.y(ind(0))) / lag;
                else
                    p0s.row(1) = pow(m.y(ind(1)) / m.y(ind(0)), 1 / lag);
            }
        }
    }
    m.p0 = join_cols(p0, p0s);
    // inputs
    if (m.u.n_cols > 0){
        m.nPar(3) = m.u.n_rows;
        vec Beta, stdBeta, eOut;
        double BIC, AIC, AICc;
        regress(m.y - nanMean(m.y), m.u.cols(0, m.y.n_rows - 1).t(), Beta, stdBeta, eOut, BIC, AIC, AICc);
        m.p0 = join_cols(m.p0, Beta);
    }
    m.y = yObs;
    // ARMA
    if (sum(m.arma)){
        m.nPar(4) = sum(m.arma);
        vec aux(m.nPar(4) + m.nPar(2), fill::zeros);
        m.p0 = join_cols(m.p0, aux);
    }
    ////// ADDED CORRECTION for initial alpha, beta, gamma running llik function
    uvec indPar(m.nPar(0) + m.nPar(1));
    uword npar = 1;
    if (m.trend[0] != 'N'){
        indPar(npar) = 1;
        npar++;
    }
    if (m.trend.length() > 1){
        indPar(npar) = 2;
        npar++;
    }
    if (m.seasonal[0] != 'N'){
        indPar(npar) = 3;
    }
    if (true){  // One sort of initial conditions for alpha, beta, phi, gamma
        /*
        if (noUser && m.seasonal == "N" && sum(m.arma) > 0){
            vec p0aux = {0.5, 0.1, 0.97, 0.1};
            p0 = p0aux.rows(indPar);
            untrans(p0, m.limits);
        } else
        */
        if (noUser){
            vec pauxi = m.p0, pauxCol, pBest = m.p0;
            rowvec alphaL, betaL, gammaL, phiL;
            // Pesos de intervalos de rango de cada parámetro
            mat pesos = {{0.5,  0.5,  0.7,  0.7, 0.3, 0.3},
                         {0.2,  0.2,  0.14, 0.14, 0.3, 0.3},
                         {0.95, 0.95, 0.95, 0.95, 0.95, 0.95},
                         {0.2, 0.8,   0.33,  1.33, 0.14, 0.56}};
    //        mat pesos = {{0.5,  0.5,  0.5, 0.5, 0.7,  0.7, 0.3, 0.3},
    //                     {0.2,  0.2,  0.6, 0.6, 0.14, 0.14, 0.3, 0.3},
    //                     {0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95},
    //                     {0.2, 0.8,   0.2,  0.8, 0.33,  1.33, 0.14, 0.56}};
            // Trend models: same candidates with small beta (beta = 0.01 alpha)
            if (m.trend[0] != 'N'){
                mat pesosB = pesos;
                pesosB.row(1).fill(0.01);
                pesos = join_horiz(pesos, pesosB);
            }
            alphaL = (1 - pesos.row(0)) * m.alphaL(0) + pesos.row(0) * m.alphaL(1);
            betaL = (1 - pesos.row(1)) * m.betaL(0) + pesos.row(1) % alphaL;
            phiL = (1 - pesos.row(2)) * m.phiL(0) + pesos.row(2) * m.phiL(1);
            gammaL = (1 - pesos.row(3)) * m.gammaL(0) + pesos.row(3) % (1 - alphaL);
            mat p0all = join_vert(alphaL, betaL, phiL, gammaL);
            p0all = p0all.rows(indPar);
            double llikVal, optVal = 1e6;
            // One candidate per column
            for (uword i = 0; i < p0all.n_cols; i++){
                pauxCol = p0all.col(i);
                untransETS(&m, pauxCol);
                //pauxi = join_cols(pauxCol, p0s);
                pauxi.rows(0, pauxCol.n_rows - 1) = pauxCol;
                llikVal = llikETS(pauxi, &m);
                if (llikVal < optVal){
                    optVal = llikVal;
                    pBest = pauxi;
                }
            }
            m.p0 = pBest;
        }
    }
/*        if (noUser)
            m.p0 = p0;
        else
            m.p0 = join_cols(m.p0user.rows(indPar), p0s);
    } else {
        m.p0 = join_cols(p0, p0s);
    }
*/
}
// Initial ETS matrices for linear model
void initEtsMatrices(ETSmodel& m){
    int ns, nsTS;
    nsTS = m.ns(0) + m.ns(1);
    ns = nsTS + (m.modelType == 0) * m.ns(2);
    if (m.modelType == 2){
        m.w.zeros(1);
        m.F.zeros(ns, 1);
        m.g.zeros(ns);
    } else {
        m.w.zeros(ns);
        m.F.zeros(ns, ns);
        m.g.zeros(ns);
        m.w(0) = 1.0;
        m.F(0, 0) = 1.0;
        if (m.trend == "A" || m.trend == "Ad"){
            m.w(1) = 1.0;
            m.F(0, 1) = 1.0;
            m.F(1, 1) = 1.0;
        }
        if (m.modelType < 2 && m.seasonal != "N"){
            m.w(ns - 1) = 1.0;
            m.F.submat(m.ns(0) + 1, m.ns(0), nsTS - 1, nsTS - 1) = eye(m.s - 1, m.s);
            m.F(m.ns(0), nsTS - 1) = 1.0;
        }
    }
    // inputs
    if (m.u.n_rows > 0)
        m.d.set_size(m.u.n_rows);
}
// Check and divide model into components
void modelDivide(string& model, string& error, string& trend, string& seasonal, bool& errorExit, string& errorText){
    error = model[0];
    if (model.length() == 3){
        trend = model[1];
        seasonal = model[2];
    } else {
        trend = model.substr(1, 2);
        seasonal = model[3];
    }
    if ((error != "M" && error != "A" && error != "?") ||
        (trend != "N" && trend[0] != 'M' && trend[0] != 'A' && trend != "?") ||
        (seasonal != "N" && seasonal != "A" && seasonal != "M" && seasonal != "?")){
        addError(errorText, errorExit, "Invalid model name!!");
    }
}
// Parameter transformation
void trans(vec& p, mat limits){
  p = exp(p);
  p = limits.col(0) + (limits.col(1) - limits.col(0)) % p / (1 + p);
}
// Parameter un transformation
void untrans(vec& p, mat limits){
    p = log((p - limits.col(0)) / (limits.col(1) - p));
}
// Parameter transformation derivatives
vec dtrans(vec& p, mat limits){
    p = exp(p);
    return p % (limits.col(1) - limits.col(0)) / ((1 + p) % (1 + p));
}
// Find all combinations of models to estimate in identification process
void findModels(string error, string trend, string seasonal, bool identAll, vector<string>& allModels){
    int nTrendModels, nSeasonalModels, nErrorModels;
    vector <string> trendModels, seasonalModels, errModels;
    // Possible trends
    chopString(trend, "/", trendModels);
    nTrendModels = trendModels.size();
    // Possible seasonals
    chopString(seasonal, "/", seasonalModels);
    nSeasonalModels = seasonalModels.size();
    // Possible error models
    chopString(error, "/", errModels);
    nErrorModels = errModels.size();
    // All possible models
    // int count = 0;
    string cModel;
    for (int k = 0; k < nErrorModels; k++){
        for (int i = 0; i < nTrendModels; i++){
            for (int j = 0; j < nSeasonalModels; j++){
                cModel = errModels[k];
                cModel.append(trendModels[i]).append(seasonalModels[j]);
                if (identAll || (trendModels[i][0] != 'M' && cModel != "ANM" && cModel != "AAM" && cModel != "AAdM")){
                    allModels.push_back(cModel);
                }
            }
        }
    }
}
// Number of parameters of a model as forecast::ets counts them: alpha and initial level, beta and
// initial slope, phi, gamma and s - 1 initial seasonal states; plus inputs and ARMA terms
int etsNpars(const string& model, int s, int nu, int narma){
    int npars = 2;
    if (model[1] != 'N')
        npars += 2;
    if (model.length() > 3)
        npars++;
    if (model[model.length() - 1] != 'N' && s > 1)
        npars += s;
    return npars + nu + narma;
}
// Number of observations (finite values of y)
uword etsNobs(const ETSmodel& m){
    uword n = 0;
    for (uword i = 0; i < m.y.n_elem; i++)
        if (std::isfinite(m.y(i)))
            n++;
    return n;
}
// Keeps the models with more than npars + 4 observations, as forecast::ets. If none is left, the
// same models without seasonal component are tried, and then without trend; the models without
// trend nor seasonal are kept even if they do not pass the test
void enoughDataModels(vector<string>& models, uword nObs, int s, int nu){
    vector<string> keep;
    for (int simplify = 0; simplify < 3 && keep.empty(); simplify++){
        for (string model : models){
            if (simplify > 0)
                model[model.length() - 1] = 'N';
            if (simplify > 1)
                model = model.substr(0, 1) + "NN";
            bool repeated = std::find(keep.begin(), keep.end(), model) != keep.end();
            if (!repeated && (int)nObs > etsNpars(model, s, nu, 0) + 4)
                keep.push_back(model);
        }
    }
    if (keep.empty()){
        for (string model : models){
            model = model.substr(0, 1) + "NN";
            if (std::find(keep.begin(), keep.end(), model) == keep.end())
                keep.push_back(model);
        }
    }
    models = keep;
}
// pretty model name
string prettyModel(string model){
    string pModel;
    if (model.length() == 3)
        pModel = " (" + model.substr(0, 1) + "," + pModel + model.substr(1, 1) + "," + model.substr(2, 1) + ")";
    else
        pModel = "(" + model.substr(0, 1) + "," + pModel + model.substr(1, 2) + "," + model.substr(3, 1) + ")";
    return pModel;
}
