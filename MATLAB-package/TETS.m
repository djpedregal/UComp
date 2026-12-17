classdef TETS < ETS
%TETS Runs all relevant functions for TETS modelling.
%   M = TETS(Y, Ymin=LOW) identifies, estimates, validates and forecasts a
%   TOBIT ETS (TETS) model for the time series Y censored from below at LOW.
%   M = TETS(Y, model="AAA", Ymin=LOW, Ymax=HIGH, ...) sets other options
%   (name=value).
%
%   TETS is a class, a subclass of ETS: M is a TETS object, and TETS(Y, ...)
%   does what the R function TETS does (TETSsetup and TETSvalidate). See
%   TETSforecast for details.
%
%   If no observation is at a limit (min(Ymax - Y) and min(Y - Ymin) are
%   not 0), the data are not censored and the model is an ETS model: in R,
%   TETS returns then an object of class ETS. A MATLAB class constructor
%   cannot return an object of another class, so here M is a TETS object
%   estimated as an ETS model (with ETSvalidate), with the same results as
%   in R; TETSvalidate and TETScomponents estimate it as an ETS model too.
%   TETSsetup and TETSforecast return an ETS object in that case, as in R.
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
%                     - Error: ? / A
%                     - Trend: ? / N / A / Ad
%                     - Seasonal: ? / N / A
%                   Default "???".
%     s             seasonal period of time series (1 for annual, 4 for
%                   quarterly, ...). Default: the frequency of the dates of
%                   Y (12 for monthly, 4 for quarterly, 1 for annual), or 1
%                   for a numeric vector.
%     h             forecast horizon. If the model includes inputs h is not
%                   used, the length of u is used instead. Default 2 * s.
%     criterion     information criterion for identification ("aic", "bic"
%                   or "aicc"). Default "aicc".
%     forIntervals  estimate forecasting intervals (true / false). Default
%                   false.
%     bootstrap     use bootstrap simulation for predictive distributions.
%                   Default false.
%     nSimul        number of simulation runs for bootstrap simulation of
%                   predictive distributions. Default 5000.
%     verbose       intermediate estimation output (true / false). Default
%                   false.
%     alphaL        constraints limits for alpha parameter. Default [0, 1].
%     betaL         constraints limits for beta parameter. Default alphaL.
%     gammaL        constraints limits for gamma parameter. Default alphaL.
%     phiL          constraints limits for phi parameter. Default
%                   [0.8, 0.98].
%     p0            initial values for parameter search (alpha, beta, phi,
%                   gamma, sigma2; four or five values) with constraints:
%                     - 0 < alpha < 1
%                     - 0 < beta < alpha
%                     - 0 < phi < 1
%                     - 0 < gamma < 1 - alpha
%                     - sigma2 > 0
%                   Default -99999 (none).
%     Ymin          scalar or vector of time varying censoring values from
%                   below. Default -Inf.
%     Ymax          scalar or vector of time varying censoring values from
%                   above. Default Inf.
%
%   Value:
%     An object of class TETS. Its properties are all the inputs and the
%     outputs listed below. All the functions in this package fill in part
%     of the properties of any TETS object as specified in what follows
%     (TETS fills in all of them at once):
%
%     After running TETSforecast or TETSestim:
%       p         Estimated parameters
%       criteria  Values for estimation criteria (LogLik, AIC, BIC, AICc)
%       yFor      Forecasted values of output
%       yForV     Variance of forecasted values of output
%       ySimul    Bootstrap simulations for forecasting distribution
%                 evaluation (one column per simulation)
%
%     After running TETSvalidate:
%       table     Estimation and validation table (string array, one line
%                 per element)
%       comp      Estimated components (a table, one variable per
%                 component)
%
%     After running TETScomponents:
%       comp      Estimated components
%
%     TETS also sets v, the first component (the innovations).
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
%     m1 = TETS(y);
%     m1 = TETS(y, model="MAM");
%     y.airpas = max(y.airpas, 6);      % censored from below at 6
%     m1 = TETS(y, model="AAA", Ymin=6);
%
%   See also TETSforecast, TETSsetup, TETSestim, TETSvalidate,
%   TETScomponents, ETS.

    methods
        function obj = TETS(y, options)
            arguments
                y = []
                options.u = []
                options.model = "???"
                options.s = []
                options.h = []
                options.criterion = "aicc"
                options.forIntervals = false
                options.bootstrap = false
                options.nSimul = 5000
                options.verbose = false
                options.alphaL = [0, 1]
                options.betaL = []
                options.gammaL = []
                options.phiL = [0.8, 0.98]
                options.p0 = -99999
                options.Ymin = -Inf
                options.Ymax = Inf
            end
            if nargin == 0
                % empty object, filled in by TETSsetup, with its defaults
                obj.alphaL = [0, 1];
                obj.betaL = [0, 1];
                obj.gammaL = [0, 1];
                obj.Ymin = -Inf;
                obj.Ymax = Inf;
                return
            end
            args = namedargs2cell(options);
            m1 = TETSsetup(y, args{:});
            if ~isa(m1, "TETS")
                m1 = ETSvalidate(m1);
            else
                m1 = TETSvalidate(m1);
            end
            m1.v = column(m1.comp, 1);
            if m1.verbose
                fprintf("%s", strjoin(m1.table, " "));
            end
            obj = etsCopy(obj, m1);
        end

        function disp(x)
            %DISP Print a TETS object: its estimation and validation table.
            %   disp(M) prints the table of M, validating the model first if
            %   it was not (as print in R).
            if isempty(x.y)
                builtin("disp", x);
                return
            end
            if numel(x.table) < 3
                x = TETSvalidate(x);
            end
            fprintf("%s", strjoin(x.table, " "));
        end

        function summary(object)
            %SUMMARY Print a TETS object: the same as disp.
            disp(object);
        end

        function varargout = plot(x)
            %PLOT Plot the components of a TETS object.
            %   plot(M) plots the components of M, estimating them first if
            %   they were not (TETScomponents). H = plot(M) returns the
            %   stacked plot.
            if numel(x.comp) < 2
                x = TETScomponents(x);
            end
            h = stackedplot(x.comp, Title = "Time Series Decomposition");
            if nargout > 0
                varargout{1} = h;
            end
        end

        function out = fitted(object)
            %FITTED Fitted output values of a TETS object.
            %   F = fitted(M) returns the fitted values of M (the component
            %   Fit), estimating the components first if they were not.
            if numel(object.comp) < 2
                object = TETScomponents(object);
            end
            out = column(object.comp, 2);
        end

        function out = residuals(object)
            %RESIDUALS Residuals of a TETS object.
            %   E = residuals(M) returns the residuals (innovations) of M (the
            %   component Error), estimating the components first if they
            %   were not.
            if numel(object.comp) < 2
                object = TETScomponents(object);
            end
            out = column(object.comp, 1);
        end
    end
end

function out = column(comp, i)
% comp[, i] in R: a timetable keeps its dates, a table gives a vector
if istimetable(comp)
    out = comp(:, i);
else
    out = comp{:, i};
end
end
