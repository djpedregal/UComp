// ucomp_core.cpp -- C++ extension of the Python version of UComp (UComp._core).
//
// It does what UCompC.cpp does in the R package: its three entry points
// UCompC, ETSc and TETSc are functions of this module,
//     _core.UCompC(command, y, u, model, h, lambda, ...)
//     _core.ETSc(command, y, u, model, s, h, ...)
//     _core.TETSc(command, y, u, model, s, h, ..., Ymin, Ymax)
// with the same arguments in the same order, and they return a dict with the
// same fields, in the same order, as the R list. The body of each function is
// a copy of the one in UCompC.cpp (comments included), the same as in the MEX
// gateway of the MATLAB version, so that a change there can be carried over
// line by line; only the conversion of inputs and outputs (Rcpp there,
// pybind11 here) differs. ETSc and TETSc take one more, optional, argument:
// the seed of Armadillo's random generator (bootstrap).
//
// Inputs: numbers, strings and booleans, or arrays with them (the first
// element is taken, as Rcpp's as<>() does with an R vector); arrays of
// numbers or booleans (None is an empty matrix; a vector is a column).
// Outputs, as RcppArmadillo's wrap(): an arma::vec is an n x 1 array, an
// arma::rowvec a 1 x n array, a std::vector<std::string> a list of str.
//
// The core (cpp/core) is an exact copy of the R package's src/ and is not
// edited: see cpp/compat/RcppArmadillo.h and DESIGN.md.
#include "RcppArmadillo.h"   // cpp/compat: Armadillo configured as in R, Rprintf

#include <pybind11/pybind11.h>
#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdarg>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace arma;
using namespace std;
#include "BSMmodel.h"
#include "ETSmodel.h"
#include "TETSmodel.h"

namespace py = pybind11;

// Arguments of a call: in[0] is the name of the function and in[1], in[2]...
// its arguments, as in the MEX gateway (so that the bodies are the same)
using Args = std::vector<py::object>;

// ---- Rprintf and std::cout -> sys.stdout (redirected during each call) -------
// R prints at once: every call is flushed
void Rprintf(const char* format, ...) {
    va_list args, copy;
    va_start(args, format);
    va_copy(copy, args);
    int n = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (n > 0) {
        std::vector<char> buf(static_cast<size_t>(n) + 1);
        std::vsnprintf(buf.data(), buf.size(), format, args);
        std::cout << buf.data() << std::flush;
    }
    va_end(args);
}

// ---- inputs (what Rcpp's as<>() and NumericVector/Matrix do in UCompC.cpp) ----
static py::array flat(const py::handle& a) {
    return py::module_::import("numpy").attr("ravel")(a);
}

static size_t numel(const py::handle& a) {
    if (a.is_none())
        return 0;
    return static_cast<size_t>(py::len(flat(a)));
}

static string toString(const py::handle& a) {
    if (py::isinstance<py::str>(a))
        return a.cast<string>();
    py::array f = flat(a);
    if (py::len(f) < 1)
        throw std::invalid_argument("expected a string");
    return py::str(f[py::int_(0)]).cast<string>();
}

static mat toMat(const py::handle& a) {
    if (a.is_none())
        return mat(0, 0);
    using farray = py::array_t<double, py::array::f_style | py::array::forcecast>;
    farray x = farray::ensure(a);
    if (!x)
        throw std::invalid_argument("expected an array of numbers");
    size_t nr, nc;
    if (x.ndim() == 0) {
        nr = 1; nc = 1;
    } else if (x.ndim() == 1) {
        nr = x.shape(0); nc = 1;
    } else if (x.ndim() == 2) {
        nr = x.shape(0); nc = x.shape(1);
    } else {
        throw std::invalid_argument("expected an array with at most two dimensions");
    }
    mat m(nr, nc);
    if (m.n_elem > 0)
        std::copy(x.data(), x.data() + m.n_elem, m.memptr());
    return m;
}

static vec toVec(const py::handle& a) { return vectorise(toMat(a)); }

static rowvec toRowvec(const py::handle& a) { return vectorise(toMat(a)).t(); }

static double toDouble(const py::handle& a) {
    vec v = toVec(a);
    if (v.n_elem < 1)
        throw std::invalid_argument("expected a scalar");
    return v(0);
}

// as<int>() of an R double truncates towards zero
static int toInt(const py::handle& a) { return static_cast<int>(toDouble(a)); }

static bool toBool(const py::handle& a) { return toDouble(a) != 0; }

// ---- outputs (what Rcpp's wrap() does) --------------------------------------
// arma::vec -> n x 1, arma::rowvec -> 1 x n, as RcppArmadillo returns them to R
static py::object wrap(const mat& m) {
    std::vector<py::ssize_t> shape = {static_cast<py::ssize_t>(m.n_rows),
                                      static_cast<py::ssize_t>(m.n_cols)};
    std::vector<py::ssize_t> strides = {static_cast<py::ssize_t>(sizeof(double)),
                                        static_cast<py::ssize_t>(sizeof(double) * m.n_rows)};
    py::array_t<double> out(shape, strides);
    if (m.n_elem > 0)
        std::copy(m.memptr(), m.memptr() + m.n_elem, out.mutable_data());
    return std::move(out);
}
static py::object wrap(double x) { return py::float_(x); }
static py::object wrap(int x) { return py::int_(x); }
static py::object wrap(bool x) { return py::bool_(x); }
static py::object wrap(const string& s) { return py::str(s); }
static py::object wrap(const char* s) { return wrap(string(s)); }
static py::object wrap(const vector<string>& v) { return py::cast(v); }

// Named list of outputs: the order of Rcpp's List::create(), and output("x") = ...
// replaces x if it exists (keeping its place) and appends it otherwise
class List {
public:
    template <typename T> List& operator()(const string& name, const T& value) {
        d_[py::str(name)] = wrap(value);
        return *this;
    }
    py::dict toDict() const { return d_; }
private:
    py::dict d_;
};

// Seed of Armadillo's generator (bootstrap): optional last argument
static void setSeed(const Args& inputs, size_t pos) {
    if (inputs.size() > pos && numel(inputs[pos]) > 0)
        arma_rng::set_seed(static_cast<arma_rng::seed_type>(toDouble(inputs[pos])));
}

// ---- UCompC ---------------------------------------------------------------------
static List UCompC(const Args& in) {
        if (in.size() < 21)
                throw std::invalid_argument("UCompC: 20 arguments are needed");
        string command = toString(in[1]);
        vec y = toVec(in[2]);
        mat u = toMat(in[3]);
        string model = toString(in[4]);
        int h = toInt(in[5]);
        double lambda = toDouble(in[6]);
        double outlier = toDouble(in[7]);
        bool tTest = toBool(in[8]);
        string criterion = toString(in[9]);
        vec periods = toVec(in[10]);
        vec rhos = toVec(in[11]);
        bool verbose = toBool(in[12]);
        bool stepwise = toBool(in[13]);
        vec p0 = toVec(in[14]);
        bool arma = toBool(in[15]);
        vec TVP = toVec(in[16]);
        double seas = toDouble(in[17]);
        string trendOptions = toString(in[18]);
        string seasonalOptions = toString(in[19]);
        string irregularOptions = toString(in[20]);

        // Correcting dimensions of u (k x n)
        size_t k = u.n_rows;
        size_t n = u.n_cols;
        if (k > n){
                u = u.t();
        }
        if (k == 1 && n == 2){
                u.resize(0);
        }
        int iniObs = periods.n_elem * 2 + 2;
        // Setting inputs
        SSinputs inputsSS;
        BSMmodel inputsBSM;
        if (TVP.n_elem == 1 && TVP(0) == -9999.9)
            TVP.reset();
        // Pre-processing
        bool errorExit = preProcess(y, u, model, h, outlier, criterion, periods, p0, iniObs,
                                    trendOptions, seasonalOptions, irregularOptions, TVP, lambda);
        if (errorExit)
                return List()("model", "error");
        if (sum(TVP) > 0)
                outlier = 0;
        // End of pre-processing
        // if (command == "estimate"){
                // Missing at beginning
        inputsSS.y = y.rows(iniObs, y.n_elem - 1);
        // } else {
        //         inputsSS.y = y;
        // }
        // mat uIni;
        // if (iniObs > 0 && u.n_rows > 0 && command == "estimate"){
        if (u.n_rows > 0) {
                // Missing at beginning
                inputsSS.u = u.cols(iniObs, u.n_cols - 1);
                // inputsSS.u = u.cols(iniObs, y.n_elem - 1);
                // uIni = u.cols(0, iniObs - 1);
        } else {
                inputsSS.u= u;
        }
        inputsBSM.model = model;
        inputsBSM.periods = periods;
        inputsBSM.rhos = rhos;
        inputsSS.h = h;
        inputsBSM.tTest = tTest;
        inputsBSM.criterion = criterion;
        //if (TVP(0) == -9999.99)
        //    TVP = {};
        inputsBSM.TVP = TVP;
        inputsBSM.MSOE = false;
        inputsBSM.PTSnames = false;
        inputsBSM.trendOptions = trendOptions;
        inputsBSM.seasonalOptions = seasonalOptions;
        inputsBSM.irregularOptions = irregularOptions;
        inputsSS.p0 = p0;
        inputsSS.outlier = outlier;
        inputsSS.verbose = verbose;
        inputsBSM.stepwise = stepwise;
        inputsBSM.arma = arma;
        inputsBSM.seas = seas;
        // BoxCox transformation
        if (lambda == 9999.9)
                lambda = testBoxCox(y, periods);
        inputsBSM.lambda = lambda;
        inputsSS.y = BoxCox(inputsSS.y, inputsBSM.lambda);
        y = BoxCox(y, inputsBSM.lambda);
        // Building model
        BSMclass sysBSM = BSMclass(inputsSS, inputsBSM);
        // Commands
        SSinputs inputs;
        BSMmodel inputs2;
        // if (command == "estimate"){
        sysBSM.estim(inputsSS.verbose);
        sysBSM.forecast();
        sysBSM.parLabels();
        // Missing at beginning
        if (iniObs > 0){
            inputs = sysBSM.SSmodel::getInputs();
            inputs2 = sysBSM.getInputs();
            inputs.y = y;
            inputs.u = u;
            sysBSM.SSmodel::setInputs(inputs);
            sysBSM.setInputs(inputs2);
        }
        inputs = sysBSM.SSmodel::getInputs();
        inputs2 = sysBSM.getInputs();
        if (inputs2.cycle[0] != 'n' && inputs2.cycle != "?"){
                string model1 = inputs2.model, cycle = inputs2.cycle, cycle0 = inputs2.cycle0;
                vec periods = inputs2.periods, rhos = inputs2.rhos;
                modelCorrect(model, cycle, inputsBSM.cycle0, periods, rhos);
                inputs2.model= model1, inputs2.cycle= cycle, inputs2.cycle0= cycle0;
                inputs2.periods = periods, inputs2.rhos = rhos;
                // sysBSM.setInputs(inputs2);
                // Estimating period of cycles (lines 3101 BSMmodel)
                // int nRhos = sum(inputs2.typePar == 1);
                // uword pos = inputs2.nPar(0) + nRhos;
                // uvec ind, ind1;
                // vec pInd;
                // int nPerEstim = sum(inputs2.typePar == 2);
                // if (nPerEstim > 0){
                //     ind = regspace<uvec>(pos, 1, pos + nPerEstim - 1);
                //     pos += nPerEstim;
                //     ind1 = find(inputs2.periods < 0);
                //     pInd = inputs.p(ind);
                //     constrain(pInd, inputs2.cycleLimits.rows(ind1));
                //     periods(ind1) = pInd;
                //     inputs2.periods = periods;
                // }
                sysBSM.setInputs(inputs2);
        }
        // Values to return
        inputs = sysBSM.SSmodel::getInputs();
        inputs2 = sysBSM.getInputs();
        if (!inputs2.succeed) {
             return List()("model", "error");
        }
        // Converting back to Python
        List output;
        output("model", inputs2.model)
              ("yFor", inputs.yFor)
              ("h", inputs.h)
              ("yForV", inputs.FFor)
              ("estimOk", inputs.estimOk)
              ("lambda", inputs2.lambda)
              ("periods", inputs2.periods)
              ("rhos", inputs2.rhos)
              ("p", inputs.p)
              ("p0", inputs2.p0Return)
              ("parNames", inputs2.parNames)
              ("ns", sum(inputs2.ns))
              ("criteria", inputs.criteria);
        if (command == "validate" || command == "all") {
                sysBSM.validate(false);
                // Values to return
                inputs = sysBSM.SSmodel::getInputs();
                inputs2 = sysBSM.getInputs();
                output("table", inputs.table);
                output("v", inputs.v);
                output("covp", inputs.covp);
                output("coef", inputs.coef);
        }
        if (command == "filter" || command == "smooth" || command == "disturb" || command == "all"){
                // sysBSM.initMatricesBsm(inputs2.periods, inputs2.rhos, inputs2.trend, inputs2.cycle, inputs2.seasonal, inputs2.irregular);
                // sysBSM.setSystemMatrices();
                if (command != "all")
                        sysBSM.validate(false);
                if (command == "filter"){
                        sysBSM.filter();
                } else if (command == "smooth") {
                        sysBSM.smooth(false);
                } else if (command == "disturb") {
                        sysBSM.disturb();
                }
                inputs = sysBSM.SSmodel::getInputs();
                inputs2 = sysBSM.getInputs();
                string statesN = stateNames(inputs2);
                if (command == "disturb"){
                        uvec missing = find_nonfinite(inputs.y);
                        inputs.eta.cols(missing).fill(datum::nan);
                        inputs2.eps(missing).fill(datum::nan);
                }
                // Nans at very beginning
                if (iniObs > 0 && command != "disturb"){
                        uvec missing = find_nonfinite(inputs.y.rows(0, iniObs));
                        mat P = inputs.P.cols(0, iniObs);
                        sysBSM.interpolate(iniObs);
                        if (command == "filter"){
                                sysBSM.filter();
                        } else if (command == "smooth"){
                                sysBSM.smooth(false);
                        }
                        inputs = sysBSM.SSmodel::getInputs();
                        inputs.P.cols(0, iniObs) = P;
                        inputs.v(missing).fill(datum::nan);
                }
                output("a", inputs.a);
                output("P", inputs.P);
                output("v", inputs.v);
                output("ns", sum(inputs2.ns));
                output("yFitV", inputs.F);
                output("yFit", inputs.yFit);
                output("eps", inputs2.eps);
                output("eta", inputs.eta);
                output("stateNames", statesN);
        }
        if (command == "components" || command == "all"){
                // sysBSM.initMatricesBsm(inputs2.periods, inputs2.rhos, inputs2.trend, inputs2.cycle, inputs2.seasonal, inputs2.irregular);
                // sysBSM.setSystemMatrices();
                sysBSM.components();
                inputs2 = sysBSM.getInputs();
                string compNames = inputs2.compNames;
                // Nans at very beginning
                if (iniObs > 0){
                        inputs = sysBSM.SSmodel::getInputs();
                        uvec missing = find_nonfinite(inputs.y.rows(0, iniObs));
                        //vec ytrun = inputs.y.rows(0, iniObs);
                        mat P = inputs2.compV.cols(0, iniObs);
                        sysBSM.interpolate(iniObs);
                        sysBSM.components();
                        inputs2 = sysBSM.getInputs();
                        inputs2.compV.cols(0, iniObs) = P;
                        // Setting irregular to nan
                        uvec rowI(1); rowI(0) = 0;
                        if (compNames.find("Level") != string::npos)
                                rowI++;
                        if (compNames.find("Slope") != string::npos)
                                rowI++;
                        if (compNames.find("Seasonal") != string::npos)
                                rowI++;
                        if (compNames.find("Irr") != string::npos ||
                            compNames.find("ARMA") != string::npos)
                                inputs2.comp.submat(rowI, missing).fill(datum::nan);
                }
                // Values to return
                //inputs2 = sysBSM.getInputs();
                // Converting back to Python
                output("comp", inputs2.comp);
                output("compV", inputs2.compV);
                output("m", static_cast<double>(inputs2.comp.n_rows));
                output("compNames", compNames);
        }
        return output;
}

// ---- ETSc -----------------------------------------------------------------------
static List ETSc(const Args& in) {
    if (in.size() < 20)
        throw std::invalid_argument("ETSc: 19 arguments are needed");
    setSeed(in, 20);
    // Translating inputs to armadillo data
    string command = toString(in[1]);
    vec y = toVec(in[2]);
    mat u;
    if (numel(in[3]) == 0){
        u.set_size(0, 0);
    } else {
        u = toMat(in[3]);
        if (u.n_rows > u.n_cols)
            u = u.t();
    }
    string model = toString(in[4]);
    int s = toInt(in[5]);
    int h = toInt(in[6]);
    string criterion = toString(in[7]);
    bool armaIdent = toBool(in[8]);
    bool identAll = toBool(in[9]);
    bool forIntervals = toBool(in[10]);
    bool bootstrap = toBool(in[11]);
    int nSimul = toInt(in[12]);
    bool verbose = toBool(in[13]);
    double lambda = toDouble(in[14]);
    rowvec alphaL = toRowvec(in[15]);
    rowvec betaL = toRowvec(in[16]);
    rowvec gammaL = toRowvec(in[17]);
    rowvec phiL = toRowvec(in[18]);
    vec p0 = toVec(in[19]);

    // Wrapper adaptation
    if (p0.n_elem == 1 && p0(0) == -99999){
        p0.resize(0);
    }
    string parConstraints = "standard";
    vec arma = {0, 0};
    // Creating class
    ETSmodel input;
    // BoxCox transformation
    if (lambda == 9999.9){
        vec periods;
        if (s > 1)
            periods = s / regspace(1, floor(s / 2));
        else {
            periods.resize(1);
            periods(0) = 1.0;
        }
        lambda = testBoxCox(y, periods);
    }
    if (abs(lambda) > 1)
        lambda = sign(lambda);
    input.lambda = lambda;
    input.y = BoxCox(input.y, input.lambda);
    // Creating class
    ETSclass m(input);
    m = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
                   parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0, lambda);
    if (m.inputModel.errorExit)
        return List()("errorExit", m.inputModel.errorExit)
                     ("errorText", m.inputModel.errorText);
    // End of wrapper adaptation

    // Too few data for ETS: Holt-Winters, as forecast::ets
    if (m.inputModel.holtWinters){
        m.estimHW(verbose);
        if (m.inputModel.errorExit)
            return List()("errorExit", m.inputModel.errorExit)
                         ("errorText", m.inputModel.errorText);
    }
    // Commands
    if (command == "estimate" || command == "validate"){
        if (m.inputModel.holtWinters)
            ;   // already estimated
        else if (m.inputModel.error == "?" || m.inputModel.trend == "?" || m.inputModel.seasonal == "?" || m.inputModel.armaIdent)
            m.ident(verbose);
        else {
            m.estim(verbose);
        }
        m.forecast();
        if (command== "validate")
            m.validate();
        if (bootstrap)
            m.simulate(m.inputModel.h, m.inputModel.xn);
        // Output
        return List()("p", m.inputModel.p)
                     ("comp", m.inputModel.comp)
                     ("table", m.inputModel.table)
                     ("compNames", m.inputModel.compNames)
                     ("truep", m.inputModel.truep)
                     ("model", m.inputModel.model)
                     ("criteria", m.inputModel.criteria)
                     ("yFor", m.inputModel.yFor)
                     ("yForV", m.inputModel.yForV)
                     ("ySimul", m.inputModel.ySimul)
                     ("lambda", m.inputModel.lambda);
    }
    if (command== "components"){
        if (m.inputModel.holtWinters)
            ;   // already estimated
        else if (m.inputModel.error == "?" || m.inputModel.trend == "?" || m.inputModel.seasonal == "?" || m.inputModel.armaIdent)
            m.ident(false);
        else {
            m.estim(false);
        }
        m.components();
        return List()("comp", m.inputModel.comp)
                     ("compNames", m.inputModel.compNames);
    }
    return List()("void", datum::nan);
}

// ---- TETSc ----------------------------------------------------------------------
static List TETSc(const Args& in) {
        if (in.size() < 22)
                throw std::invalid_argument("TETSc: 21 arguments are needed");
        setSeed(in, 22);
        // Translating inputs to armadillo data
        string command = toString(in[1]);
        vec y = toVec(in[2]);
        mat u;
        if (numel(in[3]) == 0){
                u.set_size(0, 0);
        } else {
                u = toMat(in[3]);
                if (u.n_rows > u.n_cols)
                        u = u.t();
        }
        string model = toString(in[4]);
        int s = toInt(in[5]);
        int h = toInt(in[6]);
        string criterion = toString(in[7]);
        bool armaIdent = toBool(in[8]);
        bool identAll = toBool(in[9]);
        bool forIntervals = toBool(in[10]);
        bool bootstrap = toBool(in[11]);
        int nSimul = toInt(in[12]);
        bool verbose = toBool(in[13]);
        double lambda = toDouble(in[14]);
        rowvec alphaL = toRowvec(in[15]);
        rowvec betaL = toRowvec(in[16]);
        rowvec gammaL = toRowvec(in[17]);
        rowvec phiL = toRowvec(in[18]);
        vec p0 = toVec(in[19]);
        vec Ymin = toVec(in[20]);
        vec Ymax = toVec(in[21]);

        // Wrapper adaptation
        if (p0.n_elem == 1 && p0(0) == -99999){
                p0.resize(0);
        }
        string parConstraints = "standard";
        vec arma = {0, 0};
        // Creating class
        // TETSmodel input;
        // BoxCox transformation
        // if (lambda == 9999.9){
        //         vec periods;
        //         if (s > 1)
        //                 periods = s / regspace(1, floor(s / 2));
        //         else {
        //                 periods.resize(1);
        //                 periods(0) = 1.0;
        //         }
        //         lambda = testBoxCox(y, periods);
        // }
        // if (abs(lambda) > 1)
        //         lambda = sign(lambda);
        // input.lambda = lambda;
        // input.y = BoxCox(input.y, input.lambda);
        // Creating class
        // TETSclass m(input);
        // m = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
        //                parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0, lambda);
        ETSmodel m1;
        TETSclass m(m1, Ymin, Ymax);
        //    ETSmodel input;
        //    TETSclass m(input, Ymax, Ymin, false);
        m = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
                       parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0, lambda,
                       Ymax, Ymin);
        if (m.data.m.errorExit)
                return List()("errorExit", m.data.m.errorExit)
                             ("errorText", m.data.m.errorText);
        // End of wrapper adaptation

        // Commands
        if (command == "estimate" || command== "validate"){
                if (m.data.m.error == "?" || m.data.m.trend == "?" || m.data.m.seasonal == "?" || m.data.m.armaIdent)
                        m.ident(verbose);
                else {
                        m.estim(verbose);
                }
                m.forecast();
                if (command == "validate")
                    m.validate();
                if (bootstrap){
                        ETSclass mETS(m.data.m);
                        mETS.simulate(m.data.m.h, m.data.m.xn);
                        m.data.m.ySimul = mETS.inputModel.ySimul;
                }
                // Output
                return List()("p", m.data.m.p)
                             ("truep", m.data.m.truep)
                             ("model", m.data.m.model)
                             ("criteria", m.data.m.criteria)
                             ("yFor", m.data.m.yFor)
                             ("yForV", m.data.m.yForV)
                             ("ySimul", m.data.m.ySimul)
                             ("comp", m.data.m.comp)
                             ("table", m.data.m.table)
                             ("compNames", m.data.m.compNames)
                             ("lambda", m.data.m.lambda);
        }
        if (command== "components"){
                if (m.data.m.error == "?" || m.data.m.trend == "?" || m.data.m.seasonal == "?" || m.data.m.armaIdent)
                        m.ident(false);
                else {
                        m.estim(false);
                }
                m.components();
                return List()("comp", m.data.m.comp)
                             ("compNames", m.data.m.compNames);
        }
        return List()("void", datum::nan);
}

// ---- the module -----------------------------------------------------------------
// Each function takes its arguments by position, in the order of UCompC.cpp, and
// returns a dict. std::cout (Rprintf included) goes to sys.stdout during the call.
template <List (*F)(const Args&)>
static py::dict call(const char* name, const py::args& args) {
    py::scoped_ostream_redirect redirect(std::cout, py::module_::import("sys").attr("stdout"));
    Args in;
    in.reserve(args.size() + 1);
    in.push_back(py::str(name));
    for (const py::handle& a : args)
        in.push_back(py::reinterpret_borrow<py::object>(a));
    return F(in).toDict();
}

PYBIND11_MODULE(_core, mod) {
    mod.doc() = "C++ core of UComp (the functions of UCompC.cpp in the R package)";
    mod.def("UCompC", [](const py::args& a) { return call<UCompC>("UCompC", a); },
            "UCompC(command, y, u, model, h, lambda, outlier, tTest, criterion, periods, rhos, "
            "verbose, stepwise, p0, arma, TVP, seas, trendOptions, seasonalOptions, "
            "irregularOptions)");
    mod.def("ETSc", [](const py::args& a) { return call<ETSc>("ETSc", a); },
            "ETSc(command, y, u, model, s, h, criterion, armaIdent, identAll, forIntervals, "
            "bootstrap, nSimul, verbose, lambda, alphaL, betaL, gammaL, phiL, p0[, seed])");
    mod.def("TETSc", [](const py::args& a) { return call<TETSc>("TETSc", a); },
            "TETSc(command, y, u, model, s, h, criterion, armaIdent, identAll, forIntervals, "
            "bootstrap, nSimul, verbose, lambda, alphaL, betaL, gammaL, phiL, p0, Ymin, Ymax"
            "[, seed])");
}
