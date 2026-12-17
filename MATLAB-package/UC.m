function m = UC(y, options)
%UC Runs all relevant functions for UC modelling.
%   M = UC(Y) identifies, estimates, forecasts, smooths, validates and
%   decomposes an Unobserved Components (UC) model for the time series Y.
%   M = UC(Y, model="llt/equal/arma(0,0)", h=12, ...) sets other options
%   (name=value).
%
%   Details:
%     UC is a function for modelling and forecasting univariate time series
%     according to Unobserved Components models (UC). It sets up the model
%     with a number of control variables that govern the way the rest of
%     functions in the package work. It also estimates the model parameters
%     by Maximum Likelihood, forecasts the data, performs smoothing,
%     estimates model disturbances, estimates components and shows
%     statistical diagnostics. Standard methods applicable to UComp objects
%     are disp (print), summary, plot, fitted, residuals, logLik, AIC, BIC,
%     coef, predict, tsdiag (see UComp).
%
%     The estimation runs in compiled code: Ctrl-C does not stop it.
%
%   Arguments:
%     Y                 a time series to forecast: a numeric vector or a
%                       regular timetable with one variable (monthly,
%                       quarterly, annual...). This is the only input
%                       required. If a vector, the additional input periods
%                       should be supplied compulsorily (see below).
%     u                 a matrix of external regressors included only in
%                       the observation equation (one per row or one per
%                       column). If the output wanted to be forecast, matrix
%                       u should contain future values for inputs. Default
%                       [].
%     model             the model to estimate. It is a single string
%                       indicating the type of model for each component. It
%                       allows two formats "trend/seasonal/irregular" or
%                       "trend/cycle/seasonal/irregular". The possibilities
%                       available for each component are:
%                         - Trend: ? / none / rw / irw / llt / dt / td;
%                         - Seasonal: ? / none / equal / different;
%                         - Irregular: ? / none / arma(0, 0) / arma(p, q) -
%                           with p and q integer positive orders;
%                         - Cycles: ? / none / combination of positive or
%                           negative numbers. Positive numbers fix the
%                           period of the cycle while negative values
%                           estimate the period taking as initial condition
%                           the absolute value of the period supplied.
%                           Several cycles with positive or negative values
%                           are possible and if a question mark is included,
%                           the model test for the existence of the cycles
%                           specified. The following are valid examples with
%                           different meanings: 48, 48?, -48, -48?, 48+60,
%                           -48+60, -48-60, 48-60, 48+60?, -48+60?, -48-60?,
%                           48-60?.
%                       Default "?/none/?/?".
%     h                 forecast horizon. If the model includes inputs h is
%                       not used, the length of u is used instead. Default
%                       24.
%     lambda            Box-Cox transformation lambda, [] for automatic
%                       estimation. Default 1.
%     outlier           critical level of outlier tests. If NaN it does not
%                       carry out any outlier detection (default). A
%                       positive value indicates the critical minimum t test
%                       for outlier detection in any model during
%                       identification. Three types of outliers are
%                       identified, namely Additive Outliers (AO), Level
%                       Shifts (LS) and Slope Change (SC). Default 9999.
%     tTest             augmented Dickey Fuller test for unit roots used in
%                       stepwise algorithm (true / false). The number of
%                       models to search for is reduced, depending on the
%                       result of this test. Default false.
%     criterion         information criterion for identification ("aic",
%                       "bic" or "aicc"). Default "aic".
%     periods           vector of fundamental period and harmonics required.
%                       Default: from the frequency of the dates of Y
%                       (s ./ (1:floor(s / 2)) for s > 1, 1 for annual
%                       data); compulsory for a numeric vector.
%     verbose           intermediate results shown about progress of
%                       estimation (true / false). Default false.
%     stepwise          stepwise identification procedure (true / false).
%                       Default false.
%     p0                initial parameter vector for optimisation search.
%                       Default -9999.9 (none).
%     arma              check for arma models for irregular components
%                       (true / false). Default false.
%     TVP               vector of zeros and ones to indicate TVP parameters.
%                       Default [].
%     trendOptions      trend models to select amongst (e.g., "rw/llt").
%                       Default "none/rw/llt/dt".
%     seasonalOptions   seasonal models to select amongst (e.g.,
%                       "none/different"). Default "none/equal/different".
%     irregularOptions  irregular models to select amongst (e.g.,
%                       "none/arma(0,1)"). Default "none/arma(0,0)".
%
%   Value:
%     An object of class UComp. Its properties are all the inputs and the
%     outputs listed below. All the functions in this package fill in part
%     of the properties of any UComp object as specified in what follows
%     (UC fills in all of them at once):
%
%     After running UCforecast or UCestim:
%       p         Estimated parameters (a table, with their names as row
%                 names)
%       v         Estimated innovations (white noise in correctly specified
%                 models)
%       yFor      Forecasted values of output
%       yForV     Variance of forecasts
%       criteria  Value of criteria for estimated model
%       covp      Covariance matrix of parameters (a table)
%
%     After running UCvalidate:
%       table     Estimation and validation table (string array, one line
%                 per element)
%
%     After running UCcomponents:
%       comp      Estimated components (a table, one variable per
%                 component)
%       compV     Estimated components variance
%
%     After running UCfilter, UCsmooth or UCdisturb:
%       yFit      Fitted values of output
%       yFitV     Variance of fitted values of output
%       a         State estimates (a table, one variable per state)
%       P         Variance of state estimates (diagonal of covariance
%                 matrices)
%
%     After running UCdisturb:
%       eta       State perturbations estimates
%       eps       Observed perturbations estimates
%
%     If Y is a timetable, the results are timetables: yFor and yForV start
%     after the end of Y, and comp, a, P, yFit, v, eta and eps at its first
%     observation (after any leading missing values). Otherwise they are
%     numeric, or tables when they have names. Properties not computed yet
%     are NaN (NA in R).
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UC(y);
%     m1 = UC(y, model="llt/different/arma(0,0)");
%
%   See also UComp, UCforecast, UCsetup, UCvalidate, UCfilter, UCsmooth,
%   UCdisturb, UCcomponents, UChp.
arguments
    y
    options.u = []
    options.model = "?/none/?/?"
    options.h = 24
    options.lambda = 1
    options.outlier = 9999
    options.tTest = false
    options.criterion = "aic"
    options.periods = NaN
    options.verbose = false
    options.stepwise = false
    options.p0 = -9999.9
    options.arma = false
    options.TVP = []
    options.trendOptions = "none/rw/llt/dt"
    options.seasonalOptions = "none/equal/different"
    options.irregularOptions = "none/arma(0,0)"
end
args = namedargs2cell(options);
m = UCsetup(y, args{:});
m = UCcommand("all", m);
if isempty(options.u)
    m.u = [];
end
if m.verbose
    catTable(m.table);
end
end
