classdef ETS
%ETS Runs all relevant functions for ETS modelling.
%   M = ETS(Y) identifies, estimates, validates and forecasts an ETS
%   (ExponenTial Smoothing) model for the time series Y.
%   M = ETS(Y, model="MAM", h=24, ...) sets other options (name=value).
%
%   ETS is a class: M is an ETS object, and ETS(Y, ...) does what the R
%   function ETS does (ETSsetup and ETSvalidate). See ETSforecast for
%   details.
%
%   The estimation runs in compiled code: Ctrl-C does not stop it.
%
%   Arguments:
%     Y             a time series to forecast: a numeric vector or a regular
%                   timetable with one variable (monthly, quarterly,
%                   annual...). This is the only input required. If a
%                   vector, the additional input s should be supplied
%                   compulsorily (see below).
%     u             a matrix of input time series (one per column or one per
%                   row). If the output wanted to be forecast, matrix u
%                   should contain future values for inputs. Default [].
%     model         the model to estimate. It is a single string indicating
%                   the type of model for each component with one or two
%                   letters:
%                     - Error: ? / A / M
%                     - Trend: ? / N / A / Ad / M / Md
%                     - Seasonal: ? / N / A / M
%                   Default "???".
%     s             seasonal period of time series (1 for annual, 4 for
%                   quarterly, ...). Default: the frequency of the dates of
%                   Y (12 for monthly, 4 for quarterly, 1 for annual), or 1
%                   for a numeric vector.
%     h             forecast horizon. If the model includes inputs h is not
%                   used, the length of u is used instead. Default 2 * s.
%     criterion     information criterion for identification ("aic", "bic"
%                   or "aicc"). Default "aicc".
%     lambda        Box-Cox lambda parameter ([]: estimate). Default 1.
%     armaIdent     check for arma models for error component (true /
%                   false). Default false.
%     identAll      run all models to identify the best one (true / false).
%                   Default false.
%     forIntervals  estimate forecasting intervals (true / false). Default
%                   false.
%     bootstrap     use bootstrap simulation for predictive distributions.
%                   Default false.
%     nSimul        number of simulation runs for bootstrap simulation of
%                   predictive distributions. Default 5000.
%     verbose       intermediate estimation output (true / false). Default
%                   false.
%     alphaL        constraints limits for alpha parameter. Default
%                   [1e-8, 1 - 1e-8].
%     betaL         constraints limits for beta parameter. Default alphaL.
%     gammaL        constraints limits for gamma parameter. Default alphaL.
%     phiL          constraints limits for phi parameter. Default
%                   [0.8, 0.98].
%     p0            initial values for parameter search (alpha, beta, phi,
%                   gamma; always four values) with constraints:
%                     - 0 < alpha < 1
%                     - 0 < beta < alpha
%                     - 0 < phi < 1
%                     - 0 < gamma < 1 - alpha
%                   Default -99999 (none).
%
%   Value:
%     An object of class ETS. Its properties are all the inputs and the
%     outputs listed below. All the functions in this package fill in part
%     of the properties of any ETS object as specified in what follows
%     (ETS fills in all of them at once):
%
%     After running ETSforecast or ETSestim:
%       p         Estimated parameters
%       criteria  Values for estimation criteria (LogLik, AIC, BIC, AICc)
%       yFor      Forecasted values of output
%       yForV     Variance of forecasted values of output
%       ySimul    Bootstrap simulations for forecasting distribution
%                 evaluation (one column per simulation)
%
%     After running ETSvalidate:
%       table     Estimation and validation table (string array, one line
%                 per element)
%       comp      Estimated components (a table, one variable per
%                 component)
%
%     After running ETScomponents:
%       comp      Estimated components
%
%     ETS also sets v, the first component (the innovations).
%
%     If Y is a timetable, yFor, yForV, ySimul, comp and v are timetables
%     with the dates that follow those of Y; otherwise they are numeric
%     (comp is a table).
%
%   Methods:
%     disp, summary  print the estimation and validation table
%     plot           plot the components
%     fitted         fitted values
%     residuals      residuals (innovations)
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("airpas");
%     y.airpas = log(y.airpas);
%     m1 = ETS(y);
%     m1 = ETS(y, model="MAM");
%
%   See also ETSforecast, ETSsetup, ETSestim, ETSvalidate, ETScomponents.

    properties
        y = []
        u = []
        model = "???"
        s = []
        h = []
        p0 = -99999
        criterion = "aicc"
        lambda = 1
        armaIdent = false
        identAll = false
        forIntervals = false
        bootstrap = false
        nSimul = 5000
        verbose = false
        alphaL = [1e-8, 1 - 1e-8]
        betaL = [1e-8, 1 - 1e-8]
        gammaL = [1e-8, 1 - 1e-8]
        phiL = [0.8, 0.98]
        % outputs
        criteria = []
        yFor = []
        yForV = []
        comp = []
        ySimul = []
        table = ""
        p = []
        truep = []
        v = []
        % censoring limits, set by TETSsetup ([] otherwise, as NULL in R)
        Ymin = []
        Ymax = []
    end

    methods
        function obj = ETS(y, options)
            arguments
                y = []
                options.u = []
                options.model = "???"
                options.s = []
                options.h = []
                options.criterion = "aicc"
                options.lambda = 1
                options.armaIdent = false
                options.identAll = false
                options.forIntervals = false
                options.bootstrap = false
                options.nSimul = 5000
                options.verbose = false
                options.alphaL = [1e-8, 1 - 1e-8]
                options.betaL = []
                options.gammaL = []
                options.phiL = [0.8, 0.98]
                options.p0 = -99999
            end
            if nargin == 0
                % empty object, filled in by ETSsetup
                return
            end
            args = namedargs2cell(options);
            m1 = ETSsetup(y, args{:});
            m1 = ETSvalidate(m1);
            m1.v = firstColumn(m1.comp);
            if m1.verbose
                fprintf("%s", strjoin(m1.table, " "));
            end
            obj = m1;
        end

        function disp(x)
            %DISP Print an ETS object: its estimation and validation table.
            %   disp(M) prints the table of M, validating the model first if
            %   it was not (as print in R).
            if isempty(x.y)
                builtin("disp", x);
                return
            end
            if numel(x.table) < 3
                x = ETSvalidate(x);
            end
            fprintf("%s", strjoin(x.table, " "));
        end

        function summary(object)
            %SUMMARY Print an ETS object: the same as disp.
            disp(object);
        end

        function varargout = plot(x)
            %PLOT Plot the components of an ETS object.
            %   plot(M) plots the components of M, estimating them first if
            %   they were not (ETScomponents). H = plot(M) returns the
            %   stacked plot.
            if numel(x.comp) < 2
                x = ETScomponents(x);
            end
            h = stackedplot(x.comp, Title = "Time Series Decomposition");
            if nargout > 0
                varargout{1} = h;
            end
        end

        function out = fitted(object)
            %FITTED Fitted output values of an ETS object.
            %   F = fitted(M) returns the fitted values of M (the component
            %   Fit), estimating the components first if they were not.
            if numel(object.comp) < 2
                object = ETScomponents(object);
            end
            out = column(object.comp, 2);
        end

        function out = residuals(object)
            %RESIDUALS Residuals of an ETS object.
            %   E = residuals(M) returns the residuals (innovations) of M (the
            %   component Error), estimating the components first if they
            %   were not.
            if numel(object.comp) < 2
                object = ETScomponents(object);
            end
            out = column(object.comp, 1);
        end
    end
end

function out = firstColumn(comp)
out = column(comp, 1);
end

function out = column(comp, i)
% comp[, i] in R: a timetable keeps its dates, a table gives a vector
if istimetable(comp)
    out = comp(:, i);
else
    out = comp{:, i};
end
end
