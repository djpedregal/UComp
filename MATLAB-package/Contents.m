% UComp: automatic UC, ETS and TETS time series models
% Version 7.0.0 (R2022b) 16-Dec-2026
%
% Unobserved Components (UC) models
%   UC            - Runs all relevant functions for UC modelling.
%   UCsetup       - Sets up UC general univariate models.
%   UCforecast    - Estimates and forecasts UC general univariate models.
%   UCestim       - Estimates and forecasts UC models.
%   UCvalidate    - Shows a table of estimation and diagnostics results for UC models.
%   UCcomponents  - Estimates unobserved components of UC models.
%   UCfilter      - Runs the Kalman Filter for UC models.
%   UCsmooth      - Runs the Fixed Interval Smoother for UC models.
%   UCdisturb     - Runs the Disturbance Smoother for UC models.
%   UCcommand     - Auxiliary function for UC modelling.
%   UChp          - Hodrick-Prescott filter estimation.
%   UComp         - Class of the Unobserved Components (UC) models of UComp.
%   coef          - Extracts model coefficients of a UComp object.
%   getp0         - Get initial conditions for parameters of a UComp object.
%
% ExponenTial Smoothing (ETS) models
%   ETS           - Runs all relevant functions for ETS modelling.
%   ETSsetup      - Sets up ETS general univariate models.
%   ETSforecast   - Estimates and forecasts ETS general univariate models.
%   ETSestim      - Estimates and forecasts ETS models.
%   ETSvalidate   - Shows a table of estimation and diagnostics results for ETS models.
%   ETScomponents - Estimates components of ETS models.
%
% TOBIT ETS (TETS) models for censored series
%   TETS          - Runs all relevant functions for TETS modelling.
%   TETSsetup     - Sets up TOBIT TETS general univariate models.
%   TETSforecast  - Estimates and forecasts TOBIT TETS general univariate models.
%   TETSestim     - Estimates and forecasts TOBIT TETS models.
%   TETSvalidate  - Shows a table of estimation and diagnostics results for TOBIT TETS models.
%   TETScomponents - Estimates components of TOBIT TETS models.
%
% Methods of the model objects (UComp, ETS and TETS)
%   disp, summary, plot, fitted, residuals (all); logLik, AIC, BIC, predict,
%   tsdiag (UComp).
%
% Box-Cox transformation
%   box_cox       - Runs Box-Cox transform of a time series.
%   inv_box_cox   - Runs inverse of Box-Cox transform of a time series.
%   invBoxCox     - Inverse of Box-Cox transformation with confidence bands.
%   auxInvBoxCox  - Inverse of Box-Cox transformation.
%
% Forecast evaluation
%   Accuracy      - Accuracy for time series y and several forecasting methods py.
%   slide         - Rolling forecasting of a matrix of time series.
%   plotSlide     - Plot summarised results from slide.
%
% Diagnostics
%   tests         - Tests on a time series.
%   tsDisplay     - Displays time series plot with autocorrelation functions.
%   sumStats      - Summary statistics of a matrix of variables.
%   gaussTest     - Gaussianity tests.
%   ident         - Autocorrelation functions of a time series.
%   plotBar       - Plot variable in bars.
%   plotAcfPacf   - Plot of ACF and PACF.
%   cusum         - Cusum and cusumsq tests.
%   varTest       - Ratio of variances test.
%
% Data
%   load_data     - Datasets of UComp (airpas, ch4, gdp, ipi, OECDgdp, sales, USgdp).
%
% UComp is also an R package (CRAN). The MATLAB version uses the same C++
% core and reproduces its results. See README.md.

% Copyright (C) Diego J. Pedregal. License GPL-3 (see LICENSE).
