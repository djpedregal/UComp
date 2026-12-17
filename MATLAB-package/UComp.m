classdef UComp
%UCOMP Class of the Unobserved Components (UC) models of UComp.
%   A UComp object holds a UC model: its inputs (the options of UC) and the
%   outputs of the functions that estimate, validate and decompose it. It is
%   made by UC, UCforecast or UCsetup (see UC for its properties), and the
%   other functions of the UC family fill in its properties.
%
%   Standard methods applicable to UComp objects are disp (print), summary,
%   plot, fitted, residuals, logLik, AIC, BIC, coef, predict, tsdiag.
%
%   Methods:
%     disp, summary  validate the model and print the estimation and
%                    validation table (UCvalidate)
%     plot           plot the components (UCcomponents first, if needed)
%     fitted         fitted values of the output (yFit)
%     residuals      standardised innovations (v; UCfilter first, if
%                    needed)
%     logLik         log-likelihood; [LL, DF, NOBS] = logLik(M) also gives
%                    the number of parameters minus one and of observations
%     AIC, BIC       information criteria (divided by the number of
%                    observations, see UC)
%     coef           estimated parameters (p; UCvalidate first, if needed).
%                    A function of the package, not a method: a method
%                    cannot have the name of the property coef (the field
%                    coef of R)
%     predict        forecasts with prediction intervals:
%                    predict(M, newdata=Y, n_ahead=H, level=0.95)
%     tsdiag         diagnostic plots: tsdiag(M, gof_lag=10)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = UCforecast(y, model="llt/equal/arma(0,0)");
%     class(m1)
%     coef(m1)
%     f1 = predict(m1);
%
%   See also UC, UCforecast, UCsetup, UCvalidate, UCcomponents, UCfilter,
%   UCsmooth, UCdisturb.

    properties
        y = []
        u = []
        model = "?/none/?/?"
        h = 24
        lambda = 1
        arma = false
        outlier = -9999
        tTest = false
        criterion = "aic"
        periods = NaN
        rhos = NaN
        verbose = false
        stepwise = false
        p0 = -9999.9
        criteria = NaN
        TVP = -9999.9
        trendOptions = "none/rw/llt/dt"
        seasonalOptions = "none/equal/different"
        irregularOptions = "none/arma(0,0)"
        % outputs (NaN: NA in R, not computed yet)
        seas = 1
        comp = NaN
        compPlus = NaN
        compMinus = NaN
        coef = NaN
        p = NaN
        covp = NaN
        v = NaN
        yFit = NaN
        yFor = NaN
        yFitV = NaN
        yForV = NaN
        a = NaN
        P = NaN
        eta = NaN
        eps = NaN
        estimOk = "Not estimated"
        table = NaN
        % set by UCcommand, as in R ([]: NULL)
        hidden = []
        compV = []
    end

    methods
        function obj = UComp()
            %UCOMP Empty UComp object, filled in by UCsetup.
        end

        function disp(x)
            %DISP Print a UComp object: validate it and print its table.
            %   disp(M) runs UCvalidate on M and prints the estimation and
            %   validation table, as print in R (the model is estimated
            %   again).
            if isempty(x.y)
                builtin("disp", x);
                return
            end
            if x.model ~= "error"
                UCvalidate(x, printScreen=true);
            else
                error("UComp:print", "ERROR: Model is not valid!!");
            end
        end

        function summary(object)
            %SUMMARY Print a UComp object: the same as disp.
            disp(object);
        end

        function varargout = plot(x)
            %PLOT Plot the components of a UComp object.
            %   plot(M) plots the components of M, estimating them first if
            %   they were not (UCcomponents). H = plot(M) returns the stacked
            %   plot.
            checkModel(x, "plot");
            if numel(x.comp) < 2
                VERBOSE = x.verbose;
                x.verbose = false;
                x = UCcomponents(x);
                x.verbose = VERBOSE;
            end
            h = stackedplot(x.comp, Title = "Time Series Decomposition");
            if nargout > 0
                varargout{1} = h;
            end
        end

        function out = fitted(object)
            %FITTED Fitted output values of a UComp object.
            %   F = fitted(M) returns the fitted values of M (yFit).
            %   As in R, it stops with "object 'x' not found" when M has no
            %   fitted values (an object of UCforecast or UCestim): the R
            %   method refers to an object x that does not exist before it
            %   could run UCsmooth.
            checkModel(object, "fitted");
            if numel(object.yFit) < 2
                error("UComp:fitted", "object 'x' not found");
            end
            out = object.yFit;
        end

        function out = residuals(object)
            %RESIDUALS Standardised innovations of a UComp object.
            %   E = residuals(M) returns the innovations of M (v), running
            %   UCfilter first if M has no fitted values.
            checkModel(object, "residuals");
            if numel(object.yFit) < 2
                VERBOSE = object.verbose;
                object.verbose = false;
                object = UCfilter(object);
                object.verbose = VERBOSE;
            end
            out = object.v;
        end

        function [out, df, nobs] = logLik(object)
            %LOGLIK Log-likelihood of a UComp object.
            %   LL = logLik(M) is the log-likelihood at the optimum.
            %   [LL, DF, NOBS] = logLik(M) also gives the attributes of the R
            %   logLik object: DF, the number of parameters minus one, and
            %   NOBS, the number of observations.
            checkModel(object, "logLik");
            out = object.criteria(1);
            df = numel(values(object.p)) - 1;
            nobs = numel(values(object.y));
        end

        function out = AIC(object, varargin)
            %AIC Akaike information criterion of a UComp object.
            %   A = AIC(M) is AIC = -2 (ln(L) - k) / n, where ln(L) is the
            %   log-likelihood at the optimum, k is the number of parameters
            %   plus non-stationary states and n is the number of
            %   observations. Mind that this formulation differs from the
            %   usual definition that does not divide by n. Other inputs
            %   (k, the penalty per parameter, in R) are ignored.
            checkModel(object, "AIC");
            out = object.criteria(2);
        end

        function out = BIC(object, varargin)
            %BIC Bayesian (Schwarz) information criterion of a UComp object.
            %   B = BIC(M) is BIC = (-2 ln(L) + k ln(n)) / n, where ln(L) is
            %   the log-likelihood at the optimum, k is the number of
            %   parameters plus non-stationary states and n is the number of
            %   observations. Mind that this formulation differs from the
            %   usual definition that does not divide by n.
            checkModel(object, "BIC");
            out = object.criteria(3);
        end

        function out = predict(object, options)
            %PREDICT Forecasts of a UComp object with prediction intervals.
            %   F = predict(M) runs UCfilter and returns the forecasts of M
            %   (frcst) with the lower and upper limits of their prediction
            %   intervals at the 95% level (Student t quantiles), as a
            %   timetable (if y is a timetable) or a table.
            %   F = predict(M, newdata=Y, n_ahead=H, level=0.95):
            %     newdata  new output data to apply the model to
            %     n_ahead  number of steps ahead to forecast (a scalar), or
            %              new input variables including their predictions
            %              (a matrix)
            %     level    confidence level for prediction intervals
            arguments
                object
                options.newdata = []
                options.n_ahead = []
                options.level = 0.95
            end
            checkModel(object, "predict");
            level = options.level;
            cnst = tQuantile(level + (1 - level) / 2, ...
                numel(values(object.y)) - numel(values(object.p)));
            if ~isempty(options.newdata)
                object.y = options.newdata;
            end
            if ~isempty(options.n_ahead) && isscalar(options.n_ahead)
                object.h = options.n_ahead;
            end
            if ~isempty(options.n_ahead) && ~isscalar(options.n_ahead)
                object.u = options.n_ahead;
            end
            m = UCfilter(object);
            yFit = values(m.yFit);
            yFitV = values(m.yFitV);
            pred = yFit(end - m.h + 1:end);
            predS = sqrt(yFitV(end - m.h + 1:end));
            out = [pred, pred - cnst * predS, pred + cnst * predS];
            d = tsData(object.y, "predict");
            out = tsOut(out, d, d.n, ["frcst", "lower", "upper"]);
        end

        function varargout = tsdiag(object, options)
            %TSDIAG Diagnostic plots of a UComp object.
            %   tsdiag(M) plots the standardised innovations, their
            %   autocorrelation function and the p values of the Ljung-Box
            %   test for lags 1 to 10, as tsdiag of an Arima model in R.
            %   tsdiag(M, gof_lag=L) uses lags 1 to L. H = tsdiag(M) returns
            %   the tiled layout.
            %   As in R, it stops with "argument is of length zero" when M
            %   has no inputs (u is [], as in the objects of UC and
            %   UCforecast without inputs); it works with the objects of
            %   UCsetup and UCestim, and with inputs.
            arguments
                object
                options.gof_lag = []
            end
            checkModel(object, "tsdiag");
            if numel(object.v) < 2
                object = UCfilter(object);
            end
            if isempty(object.u)
                error("UComp:tsdiag", "argument is of length zero");
            end
            gof = options.gof_lag;
            if isempty(gof)
                gof = 10;
            end
            h = tsdiagPlot(object.v, gof);
            if nargout > 0
                varargout{1} = h;
            end
        end
    end
end

function checkModel(x, fun)
if x.model == "error"
    error("UComp:" + fun, "ERROR: Model is not valid!!");
end
end

function x = values(x)
% Numbers of a field (timetable, table or numeric)
if istimetable(x) || istable(x)
    x = x{:, :};
end
end

function q = tQuantile(p, df)
% qt(p, df) in R without the Statistics Toolbox
if df <= 0 || p <= 0 || p >= 1
    q = NaN;
    return
end
x = betaincinv(2 * min(p, 1 - p), df / 2, 0.5);
q = sqrt(df * (1 - x) / x);
if p < 0.5
    q = -q;
end
end
