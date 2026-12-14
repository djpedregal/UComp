// Hacer version R, MATLAB y Python
// #include "ETSmodel.h"

// Tobit Exponential Smoothing models
struct TETSmodel{
    ETSmodel m;
    vec Ymax,       // Censorship from above
        Ymin;       // Censorship from below
    bool userSigma = false;     // initial error standard deviation given by the user in p0
};
/**************************
* Model CLASS TETS
***************************/
class TETSclass{
public:
    TETSmodel data;
    TETSclass(ETSmodel m, vec Ymin, vec Ymax){
        TETSmodel data;
        data.m = m;
        data.Ymax = Ymax;
        data.Ymin = Ymin;
        this->data = data;
    };
//    ETSmodel m;
//    vec Ymax, Ymin;
//    bool errorExit = false;
//    TETSclass(ETSmodel m, vec Ymax, vec Ymin, bool errorExit){
//        this->m = m;
//        this->Ymax = Ymax;
//        this->Ymin = Ymin;
//        this->errorExit = errorExit;
//    };
//    void interpolate();
    void estim(bool);
    void validate();
    void forecast();
    // void simulate(uword, vec);
    void ident(bool);
    void components();
};
/****************************************************
// TETS functions declarations
****************************************************/
// pre-process of user inputs
TETSclass preProcess(vec, mat, string, int, int, bool, string, bool, rowvec, rowvec, rowvec, rowvec,
                     string, bool, bool, int, vec, bool, vec, double, vec, vec);
// Loglik computation
double llikTETS(vec&, void*);
// Gracient of Loglik
vec gradTETS(vec&, void*, double&, int&);
// Log of the standard normal cdf
double logNormCdf(double);
// Log-likelihood of one observation of a Tobit model (0 for missing data)
double logLikTobit(double, double, double, double, double);
// One step ahead prediction
void oneStep(double, vec&, vec&, vec&, double, double, double, bool,
             double&, vec&, double&, double&);
// System matrices for given p
// void tetsMatrices(TETSmodel*, vec);
/****************************************************
// TETS functions implementations
****************************************************/
// Estimation (the last parameter is the log of the error standard deviation)
void TETSclass::estim(bool verbose){
    // With multiplicative errors sigma is relative to the level: its initial value is the
    // standard deviation of the ETS innovations (relative errors) at the initial parameters
    if (data.m.error == "M" && !data.userSigma){
        uword np = data.m.p0.n_elem;
        vec pETS = data.m.p0.head(np - 1);
        llikETS(pETS, &data.m);
        double nObs = data.m.y.n_elem - data.m.missing.n_elem;
        if (isfinite(data.m.loge2))
            data.m.p0(np - 1) = 0.5 * (data.m.loge2 - log(nObs));
    }
    estimETS(data.m, llikTETS, gradTETS, &data,
             [](ETSmodel& m, const vec& p, double obj, int nObs){
                 m.sigma2 = exp(2 * p(p.n_elem - 1));
                 return -nObs * obj;
             }, verbose);
}
// Validation
void TETSclass::validate(){
    ETSclass m(data.m);
    bool VERBOSE = m.inputModel.verbose;
    m.inputModel.verbose = false;
    // ETS Validation
    m.inputModel.p = m.inputModel.p.rows(0, m.inputModel.p.n_elem - 2);
    m.validate();
    components();
    // data.m.comp = m.inputModel.comp;
    // data.m.compNames = m.inputModel.compNames;
    // Manipulating output table
    // Replacing second part of table
    for (size_t i = 0; i < m.inputModel.table.size(); ++i) {
        std::string line = m.inputModel.table[i];
        if (line.find("Summary") != std::string::npos) {
            break;
        }
        data.m.table.push_back(line);
    }
    //Second part of table
    data.m.table.push_back("   Summary statistics:\n");
    data.m.table.push_back("-------------------------------------------------------------\n");
    uvec auxx = find_finite(data.m.comp.col(0));
    if (auxx.n_elem < 5){
        data.m.table.push_back("  All innovations are NaN!!\n");
    } else {
        outputTable(data.m.comp.submat(0, 0, data.m.y.n_elem - 1, 0), data.m.table);
    }
    data.m.table.push_back("-------------------------------------------------------------\n");
    string firstLine = data.m.table[1];
    data.m.table[1].replace(7, 1, " TOBIT T");
    m.inputModel.verbose = VERBOSE;
}
// Identification
void TETSclass::ident(bool verbose){
    wall_clock timer;
    timer.tic();
    // Error variance
    vec evar(1);
    evar(0) = data.m.p0(data.m.p0.n_elem - 1);
    // Finding models
    vector<string> allModels;
    string error, trend, seasonal;
    if (data.m.error == "?"){
        if (data.m.negative)
            error = "A";
        else
            error = "A/M";
    } else {
        error = data.m.error;
    }
    if (data.m.trend == "?"){
        if (data.m.negative)
            trend = "N/A/Ad";
        else
            trend = "N/A/Ad/M/Md";
    } else {
        trend = data.m.trend;
    }
    if (data.m.seasonal == "?"){
        if (data.m.negative)
            seasonal = "N/A";
        else
            seasonal = "N/A/M";
    } else {
        seasonal = data.m.seasonal;
    }
    findModels(error, trend, seasonal, data.m.identAll, allModels);
    enoughDataModels(allModels, etsNobs(data.m), data.m.userS, data.m.u.n_rows);
    // output if verbose
    if (verbose){
        if (data.m.missing.n_elem > 0){
            Rprintf("--------------------------------------------------------\n");
            Rprintf("   Identification with %1i missing data.\n", (int)data.m.missing.n_elem);
        }
        Rprintf("--------------------------------------------------------\n");
        Rprintf("    Model            AIC           BIC          AICc\n");
        Rprintf("--------------------------------------------------------\n");
    }
    // Estimation loop
    //    bool ARMAESTIM = inputModel.armaIdent;
    //    inputModel.armaIdent = false;
    setModel(data.m, allModels[0], data.m.userS);
    data.m.p0 = join_vert(data.m.p0, evar);
    TETSclass m1(data.m, data.Ymin, data.Ymax);
    m1.data.userSigma = data.userSigma;
    m1.estim(false);
    if (verbose){
        Rprintf("  %*s: %13.4f %13.4f %13.4f\n", 8, prettyModel(allModels[0]).c_str(),
               m1.data.m.criteria(1), m1.data.m.criteria(2), m1.data.m.criteria(3));
    }
    data.m = m1.data.m;
    uword crit;
    if (data.m.criterion == "aicc")
        crit = 3;
    else if (data.m.criterion == "aic")
        crit = 1;
    else
        crit = 2;
    for (uword i = 1; i < allModels.size(); i++){
        setModel(m1.data.m, allModels[i], data.m.userS);
        m1.data.m.p0 = join_vert(m1.data.m.p0, evar);
        m1.estim(false);
        if (verbose){
            Rprintf("  %*s: %13.4f %13.4f %13.4f\n", 8, prettyModel(allModels[i]).c_str(),
                   m1.data.m.criteria(1), m1.data.m.criteria(2), m1.data.m.criteria(3));
        }
        if (m1.data.m.criteria[crit] < data.m.criteria[crit])
            data.m = m1.data.m;
    }
   if (verbose){
        double nSeconds = timer.toc();
        Rprintf("--------------------------------------------------------\n");
        Rprintf("  Identification time: %10.5f seconds\n", nSeconds);
        Rprintf("--------------------------------------------------------\n");
    }
    //    inputModel.armaIdent = ARMAESTIM;
}
// Components estimation
void TETSclass::components(){
    // Estimated components (error, fit, level, seasonal, slope, exogenous, arma)
    // Positioning alpha, beta, gamma and phi
    ETSmodel* m = &data.m;
    etsMatrices(m, m->p);
    uword n = m->y.n_elem, posSeas = 0;
    bool seas = (m->s > 1), slope = (m->trend != "N"), arma = (sum(m->arma) > 0);
    vec x = m->x0;
    bool nu = (data.m.u.n_rows > 0);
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
        fitu = repmat(data.m.d.t(), 1, m->u.n_cols) % data.m.u;
    else {
        fitu.set_size(1, data.m.y.n_elem + data.m.h);
        fitu.fill(0);
    }
    // Initializing
    m->comp.set_size(n + m->h, 3 + seas + slope + m->u.n_rows + arma);
    m->comp.fill(datum::nan);
    m->comp.submat(0, 1, n - 1, 1) = m->y;
    if (seas)
        posSeas = slope + 1;
    double sigma = sqrt(exp(2 * data.m.p(data.m.p.n_elem - 1))),
           mu, r, e, sig, cdfMin, cdfMax;
    vec future(data.m.h); future.fill(datum::nan);
    vec y = join_vert(m->y, future), Fx, k, Za(1), aux(m->h, fill::zeros),
        Ymin = join_vert(data.Ymin, aux),
        Ymax = join_vert(data.Ymax, aux);
    int ind = m->ns(0) + m->ns(1);
    for (uword t = 0; t < n + m->h; t++){
        etsPredict(m, x, mu, r, Fx, k);
        Za(0) = mu + sum(fitu.col(t));
        sig = sigma * abs(r);
        oneStep(y(t), Za, Fx, k, sig, Ymin(t), Ymax(t), t < n, e, x, cdfMin, cdfMax);
        // Storing information
        m->comp(t, 0) = e;
        m->comp(t, 1) = Za(0);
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
        cero.fill(0.0);
        m->comp(find_nonfinite(y), cero).fill(datum::nan);
    }
}
// Forecast function
void TETSclass::forecast(){
    ETSclass m1(data.m);
    m1.forecast();
    if (data.m.bootstrap)
        data.m.ySimul = m1.inputModel.ySimul;
    data.m.yFor = m1.inputModel.yFor;
    data.m.yForV = m1.inputModel.yForV;
}
// Main function
void TETS(vec y, mat u, string model, int s, int h,
          bool verbose, string criterion, bool identAll,
          rowvec alphaL, rowvec betaL, rowvec gammaL, rowvec phiL,
          string parConstraints, bool forIntervals, bool bootstrap,
          int nSimul, vec arma, bool armaIdent, vec p0, double lambda,
          vec Ymax, vec Ymin){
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
    // Ymax: Censorship from above
    // Ymin: Censorship from below

    ETSmodel m1;
    TETSclass m(m1, Ymin, Ymax);
//    ETSmodel input;
//    TETSclass m(input, Ymax, Ymin, false);
    m = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
                   parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0, lambda,
                   Ymax, Ymin);
    if (m.data.m.errorExit)
        return;
    // Estimating
    if (m.data.m.error == "?" || m.data.m.trend == "?" || m.data.m.seasonal == "?" || m.data.m.armaIdent)
        m.ident(verbose);
    else {
        m.estim(verbose);
    }
//    m.validate();
//    m.forecast();
//    m.components();
//    m.simulate(24, m.m.xn);

//    postProcess(m.m);
}
// Pre-process of user inputs
TETSclass preProcess(vec y, mat u, string model, int s, int h,
                    bool verbose, string criterion, bool identAll,
                    rowvec alphaL, rowvec betaL, rowvec gammaL, rowvec phiL,
                    string parConstraints, bool forIntervals, bool bootstrap,
                    int nSimul, vec arma, bool armaIdent, vec p0, double lambda,
                    vec Ymax, vec Ymin){
    ETSmodel input_;
    ETSclass m_(input_);
    bool errorExit = false, p0ini = false;
    string errorText;
    // checking for correct p0 dimension
    if (p0.n_elem > 0 && p0.n_elem < 4)
        addError(errorText, errorExit, "p0 should have 4 or 5 elements (alpha/phi/beta/gamma/sigma2)!!!");
    // Checking for multiplicative components
    uword ml = model.length();
    if (ml > 0){
        upper(model);
        // for (uword i = 0; i < ml; i++){
        //     if (model[i] == 'M')
        //         errorExit = true;
        // }
        // if (errorExit){
        //     Rprintf("%s", "ERROR: multiplicative components not allowed!!!\n");
        // }
    }
    TETSmodel input;
    double p0sigma = 0.5;
    if (!errorExit){
        vec p0pre = p0;
        if (p0.n_elem == 5){
            p0ini = true;
            p0sigma = p0(p0.n_elem - 1);
            p0pre = p0.rows(0, p0.n_elem - 2);
        }
        // end of p0 correction
        m_ = preProcess(y, u, model, s, h, verbose, criterion, identAll, alphaL, betaL, gammaL, phiL,
                        parConstraints, forIntervals, bootstrap, nSimul, arma, armaIdent, p0pre, lambda);
        input.m = m_.inputModel;
        errorExit = input.m.errorExit;
        errorText = input.m.errorText;
        // Too few data: ETS falls back to Holt-Winters, TETS does not
        if (input.m.holtWinters)
            addError(errorText, errorExit, input.m.shortText);
        // Additional checks specific of TETS
        uword n = y.n_elem; // + h;
        if (Ymax.has_nan() && Ymax.n_elem > 1){
            addError(errorText, errorExit, "Ymax should contain only valid values!!!");
        } else if (Ymax.has_nan()){
            Ymax.resize(n);
            Ymax.fill(datum::inf);
        } else if (Ymax.n_elem == 1){
            double aux = Ymax(0);
            Ymax.resize(n);
            Ymax.fill(aux);
        // } else if (Ymax.n_elem != n){
        //     Rprintf("%s", "ERROR: Ymax should include future values!!!\n");
        //     errorExit = true;
        } else if (Ymax.n_rows != y.n_rows) {
            addError(errorText, errorExit, "Ymax size should be the same as time series!!!");
        }
        if (Ymin.has_nan() && Ymin.n_elem > 1){
            addError(errorText, errorExit, "Ymin should contain only valid values!!!");
        } else if (Ymin.has_nan()){
            Ymin.resize(n);
            Ymin.fill(-datum::inf);
        } else if (Ymin.n_elem == 1){
            double aux = Ymin(0);
            Ymin.resize(n);
            Ymin.fill(aux);
        // } else if (Ymin.n_elem != n){
        //     Rprintf("%s", "ERROR: Ymin should include future values!!!\n");
        //     errorExit = true;
        } else if (Ymin.n_rows != y.n_rows) {
            addError(errorText, errorExit, "Ymin size should be the same as time series!!!");
        }
        if (Ymax.n_elem == Ymin.n_elem && any(Ymax <= Ymin))
            addError(errorText, errorExit, "Ymax, Ymin or both incorrect!!!");
    }
    // Creating model
    TETSclass m(input.m, Ymin, Ymax);
    m.data.Ymax = Ymax;
    m.data.Ymin = Ymin;
    m.data.m.errorExit = errorExit;
    m.data.m.errorText = errorText;
    m.data.userSigma = p0ini;
    // Adding error variance as additional parameter at the end of vector
    vec evar(1);
    if (errorExit){
        // Nothing else to do: the error is returned to R
    } else if (p0ini){
        // m.data.m.p0.insert_rows(m.data.m.p0.n_elem, log(p0sigma) / 2);
        evar(0) = p0sigma;
        m.data.m.p0 = join_vert(m.data.m.p0, log(evar) / 2);
    } else {
        vec dy = diff(m.data.m.y);
        dy = dy.rows(s, dy.n_elem - 1) - dy.rows(0, dy.n_elem - s - 1);
        evar(0) = var(dy.elem(find_finite(dy)));
        // m.data.m.p0.insert_rows(m.data.m.p0.n_elem, log(p0sigma) / 2);
        m.data.m.p0 = join_vert(m.data.m.p0, log(evar) / 2);
    }
    return m;
}
// Loglik computation
double llikTETS(vec& p, void* opt_data){
    // Converting void* to TETSmodel*
    TETSmodel* aux = (TETSmodel*)opt_data;
    const vec& Ymin = aux->Ymin;
    const vec& Ymax = aux->Ymax;
    ETSmodel* m = &aux->m;
    // Positioning alpha, beta, gamma and phi
    etsMatrices(m, p.head(p.n_elem - 1));
    double sigma = sqrt(exp(2 * p(p.n_elem - 1))),
           mu, r, e, sig, cdfMin = 0.0, cdfMax = 0.0;
    uword n = m->y.n_elem;
    vec x = m->x0, Fx, k, Za(1);
    rowvec fitu(m->y.n_elem + m->h);
    bool nu = (m->u.n_rows > 0);
    if (nu)
        fitu = m->d * m->u;
    else
        fitu.fill(0.0);
    vec llik(n);
    for (uword t = 0; t < n; t++){
        etsPredict(m, x, mu, r, Fx, k);
        Za(0) = mu + fitu(t);
        sig = sigma * abs(r);
        llik(t) = logLikTobit(m->y(t), Za(0), sig, Ymin(t), Ymax(t));
        oneStep(m->y(t), Za, Fx, k, sig, Ymin(t), Ymax(t), true, e, x, cdfMin, cdfMax);
    }
    double obj = -sum(llik) / n;
    if (!x.has_nan())
        m->xn = x;
    return obj;
}
// Log of the standard normal cdf, accurate far in the lower tail
double logNormCdf(double x){
    if (x > -30)
        return log(0.5 * std::erfc(-x / std::sqrt(2.0)));
    double x2 = x * x;
    return -0.5 * x2 - log(-x) - 0.5 * log(2 * datum::pi) + log(1 - 1 / x2 + 3 / (x2 * x2));
}
// Log-likelihood of one observation of a Tobit model (0 for missing data)
double logLikTobit(double y, double Za, double sigma, double ymin, double ymax){
    if (!std::isfinite(y))
        return 0.0;
    if (y <= ymin)
        return logNormCdf((ymin - Za) / sigma);
    if (y >= ymax)
        return logNormCdf((Za - ymax) / sigma);
    double ehat = (y - Za) / sigma;
    return -log(sigma) - 0.5 * ehat * ehat - 0.5 * log(2 * datum::pi);
}
// Gradient of Loglik
vec gradTETS(vec& p, void* opt_data, double& obj, int& nFuns){
    // Converting void* to ETSmodel*
    TETSmodel* aux = (TETSmodel*)opt_data;
    ETSmodel* m = &aux->m;
    // // Positioning alpha, beta, gamma and phi
    obj = 0.0;
    // int nPar = sum(m->nPar);
    int nPar = p.n_elem;
    nFuns = 0;
    vec grad(nPar, fill::zeros);
    // Numerical gradient: forward differences with steps relative to each parameter
    vec p0, F1 = p, inc = differential(p);
    obj = llikTETS(p, opt_data);
    for (int i = 0; i < nPar; i++){
        p0 = p;
        p0(i) += inc(i);
        inc(i) = p0(i) - p(i);      // step actually taken after rounding
        F1(i) = llikTETS(p0, opt_data);
    }
    grad = (F1 - obj) / inc;
    nFuns += nPar + 1;
    m->grad = grad;
    return grad;
}
// One step ahead prediction
void oneStep(double yt, vec& Za, vec& Fx, vec& g, double sigma, double ymin, double ymax,
             bool tln, double& e, vec& x, double& cdfMin, double&cdfMax){
    // e.resize(1);
    if (isfinite(yt) && tln){
        double lMin, lMax, pUn, pdfMin, pdfMax,
            lt, ct, ctpUn = 0.0, yhat;
        lMin = (ymin - Za(0)) / sigma;
        lMax = (ymax - Za(0)) / sigma;
        cdfMax = 1 - normcdf(lMax);
        cdfMin = normcdf(lMin);
        pUn = 1 - cdfMax - cdfMin;
        pdfMin = normpdf(lMin);
        pdfMax = normpdf(lMax);
        if (pUn < 1e-5){
            lt = 0;
            ctpUn = 0;
            yhat = 0;
        } else {
            lt = (pdfMax - pdfMin) / pUn;  // Inversa del ratio de Mills
            yhat = pUn * (Za(0) - sigma * lt);
        }
        if (!isfinite(lMin) && isfinite(lMax)){
            ct = -lMax * pdfMax;
            yhat = yhat + cdfMax * ymax;
        } else if (!isfinite(lMax) && isfinite(lMin)){
            ct = lMin * pdfMin;
            yhat = yhat + cdfMin * ymin;
        } else if (!isfinite(lMax) && !isfinite(lMin)){
            ct = 0;
        } else {
            ct = lMin * pdfMin - lMax * pdfMax;
            yhat = yhat + cdfMin * ymin + cdfMax * ymax;
        }
        if (pUn >= 1e-5)
            ctpUn = ct / pUn;
        // if (isfinite(y(t))){
        e = yt - yhat;
        x = Fx + (pUn / (1 + ctpUn - lt * lt)) * g * e;
        if (yt == ymax || yt == ymin)
            e = datum::nan;
    } else {
        e = datum::nan;
        x = Fx;
    }
}
