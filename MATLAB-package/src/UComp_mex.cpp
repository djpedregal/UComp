// UComp_mex.cpp -- MEX gateway of the MATLAB version of UComp.
//
// It does what UCompC.cpp does in the R package: its three entry points
// UCompC, ETSc and TETSc are commands of this MEX,
//     UComp_mex("UCompC", command, y, u, model, h, lambda, ...)
//     UComp_mex("ETSc", command, y, u, model, s, h, ...)
//     UComp_mex("TETSc", command, y, u, model, s, h, ..., Ymin, Ymax)
// with the same arguments in the same order, and they return a struct with
// the same fields as the R list. The body of each command is a copy of the
// one in UCompC.cpp (comments included), so that a change there can be
// carried over line by line; only the conversion of inputs and outputs
// (Rcpp there, the MATLAB Data API here) differs. ETSc and TETSc take one more,
// optional, argument: the seed of Armadillo's random generator (bootstrap).
//
// The core (src/core) is an exact copy of the R package's src/ and is not
// edited: see src/compat/RcppArmadillo.h and DESIGN.md.
#include "RcppArmadillo.h"   // src/compat: Armadillo configured as in R, Rprintf

#include "mex.hpp"
#include "mexAdapter.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace arma;
using namespace std;
#include "BSMmodel.h"
#include "ETSmodel.h"
#include "TETSmodel.h"

namespace md = matlab::data;
using MatlabEngine = std::shared_ptr<matlab::engine::MATLABEngine>;

// ---- Rprintf and std::cout -> MATLAB command window -------------------------
class MatlabStreamBuf : public std::stringbuf {
public:
    explicit MatlabStreamBuf(MatlabEngine engine) : engine_(std::move(engine)) {}
    int sync() override {
        std::string s = str();
        if (!s.empty()) {
            md::ArrayFactory f;
            engine_->feval(u"fprintf", 0,
                           std::vector<md::Array>({f.createScalar("%s"), f.createScalar(s)}));
            str("");
        }
        return 0;
    }
private:
    MatlabEngine engine_;
};

class CoutRedirect {  // restores std::cout also when an error is thrown
public:
    explicit CoutRedirect(MatlabEngine engine)
        : buf_(std::move(engine)), old_(std::cout.rdbuf(&buf_)) {}
    ~CoutRedirect() {
        std::cout.flush();
        std::cout.rdbuf(old_);
    }
private:
    MatlabStreamBuf buf_;
    std::streambuf* old_;
};

// R prints at once: every call is flushed to the command window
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
static string toString(const md::Array& a) {
    if (a.getType() == md::ArrayType::MATLAB_STRING)
        return std::string(md::StringArray(a)[0]);
    if (a.getType() == md::ArrayType::CHAR)
        return md::CharArray(a).toAscii();
    throw std::invalid_argument("expected a string");
}

static mat toMat(const md::Array& a) {
    md::ArrayDimensions d = a.getDimensions();
    size_t nEl = a.getNumberOfElements();
    size_t nr = d[0], nc = nr > 0 ? nEl / nr : 0;
    mat m(nr, nc);
    switch (a.getType()) {
        case md::ArrayType::DOUBLE: {
            md::TypedArray<double> t(a);
            std::copy(t.begin(), t.end(), m.begin());
            break;
        }
        case md::ArrayType::LOGICAL: {
            md::TypedArray<bool> t(a);
            std::transform(t.begin(), t.end(), m.begin(), [](bool b) { return b ? 1.0 : 0.0; });
            break;
        }
        default:
            throw std::invalid_argument("expected a double or logical array");
    }
    return m;
}

static vec toVec(const md::Array& a) { return vectorise(toMat(a)); }

static rowvec toRowvec(const md::Array& a) { return vectorise(toMat(a)).t(); }

static double toDouble(const md::Array& a) {
    vec v = toVec(a);
    if (v.n_elem < 1)
        throw std::invalid_argument("expected a scalar");
    return v(0);
}

// as<int>() of an R double truncates towards zero
static int toInt(const md::Array& a) { return static_cast<int>(toDouble(a)); }

static bool toBool(const md::Array& a) { return toDouble(a) != 0; }

// ---- outputs (what Rcpp's wrap() does) --------------------------------------
// arma::vec -> n x 1, arma::rowvec -> 1 x n, as RcppArmadillo returns them to R
static md::Array wrap(const mat& m) {
    md::ArrayFactory f;
    return f.createArray<double>({m.n_rows, m.n_cols}, m.begin(), m.end());
}
static md::Array wrap(double x) { md::ArrayFactory f; return f.createScalar<double>(x); }
static md::Array wrap(int x) { return wrap(static_cast<double>(x)); }
static md::Array wrap(bool x) { md::ArrayFactory f; return f.createScalar<bool>(x); }
static md::Array wrap(const string& s) { md::ArrayFactory f; return f.createScalar(s); }
static md::Array wrap(const char* s) { return wrap(string(s)); }
static md::Array wrap(const vector<string>& v) {
    md::ArrayFactory f;
    md::StringArray out = f.createArray<md::MATLABString>({v.size(), 1});
    for (size_t i = 0; i < v.size(); i++)
        out[i] = matlab::engine::convertUTF8StringToUTF16String(v[i]);
    return out;
}

// Named list of outputs: the order of Rcpp's List::create(), and output("x") = ...
// replaces x if it exists and appends it otherwise
class List {
public:
    List& set(const string& name, md::Array value) {
        for (size_t i = 0; i < names_.size(); i++) {
            if (names_[i] == name) {
                values_[i] = std::move(value);
                return *this;
            }
        }
        names_.push_back(name);
        values_.push_back(std::move(value));
        return *this;
    }
    template <typename T> List& operator()(const string& name, const T& value) {
        return set(name, wrap(value));
    }
    md::StructArray toStruct() const {
        md::ArrayFactory f;
        md::StructArray s = f.createStructArray({1, 1}, names_);
        for (size_t i = 0; i < names_.size(); i++)
            s[0][names_[i]] = values_[i];
        return s;
    }
private:
    vector<string> names_;
    vector<md::Array> values_;
};

// Seed of Armadillo's generator (bootstrap): optional last argument
static void setSeed(matlab::mex::ArgumentList& inputs, size_t pos) {
    if (inputs.size() > pos && inputs[pos].getNumberOfElements() > 0)
        arma_rng::set_seed(static_cast<arma_rng::seed_type>(toDouble(inputs[pos])));
}

// ---- UCompC ---------------------------------------------------------------------
static List UCompC(matlab::mex::ArgumentList& in) {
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
        // Converting back to MATLAB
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
                // Converting back to MATLAB
                output("comp", inputs2.comp);
                output("compV", inputs2.compV);
                output("m", static_cast<double>(inputs2.comp.n_rows));
                output("compNames", compNames);
        }
        return output;
}

// ---- ETSc -----------------------------------------------------------------------
static List ETSc(matlab::mex::ArgumentList& in) {
    if (in.size() < 20)
        throw std::invalid_argument("ETSc: 19 arguments are needed");
    setSeed(in, 20);
    // Translating inputs to armadillo data
    string command = toString(in[1]);
    vec y = toVec(in[2]);
    mat u;
    if (in[3].getNumberOfElements() == 0){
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
static List TETSc(matlab::mex::ArgumentList& in) {
        if (in.size() < 22)
                throw std::invalid_argument("TETSc: 21 arguments are needed");
        setSeed(in, 22);
        // Translating inputs to armadillo data
        string command = toString(in[1]);
        vec y = toVec(in[2]);
        mat u;
        if (in[3].getNumberOfElements() == 0){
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

// ---- the gateway ----------------------------------------------------------------
class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        MatlabEngine engine = getEngine();
        if (inputs.size() < 1)
            fail(engine, "UComp:mex", "no command given");
        try {
            CoutRedirect redirect(engine);
            const string cmd = toString(inputs[0]);
            List out;
            if (cmd == "UCompC")
                out = UCompC(inputs);
            else if (cmd == "ETSc")
                out = ETSc(inputs);
            else if (cmd == "TETSc")
                out = TETSc(inputs);
            else
                throw std::invalid_argument("unknown command '" + cmd + "'");
            outputs[0] = out.toStruct();
        } catch (const matlab::engine::MATLABException&) {
            throw;
        } catch (const std::exception& e) {
            // Rcpp turns C++ exceptions (Armadillo's included) into R errors
            fail(engine, "UComp:error", e.what());
        }
    }

private:
    [[noreturn]] void fail(const MatlabEngine& engine, const string& id, const string& msg) {
        md::ArrayFactory f;
        engine->feval(u"error", 0,
                      std::vector<md::Array>({f.createScalar(id), f.createScalar("%s"),
                                              f.createScalar(msg)}));
        throw std::logic_error(msg);  // not reached: error() throws
    }
};
