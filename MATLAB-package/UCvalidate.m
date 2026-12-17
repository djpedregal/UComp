function sys = UCvalidate(sys, options)
%UCVALIDATE Shows a table of estimation and diagnostics results for UC models.
%   M = UCvalidate(M) estimates the model, prints the table of estimation
%   and validation results and stores it in M.table. Equivalent to disp
%   (print) or summary.
%   M = UCvalidate(M, printScreen=false) does not print it.
%
%   Details:
%     The table shows information in four sections: Firstly, information
%     about the model estimated, the relevant periods of the seasonal
%     component included, and further information about convergence.
%     Secondly, parameters with their names are provided, the asymptotic
%     standard errors, the ratio of the two, and the gradient at the
%     optimum. One asterisk indicates concentrated-out parameters and two
%     asterisks signals parameters constrained during estimation. Thirdly,
%     information criteria and the value of the log-likelihood. Finally,
%     diagnostic statistics about innovations, namely, the Ljung-Box Q test
%     of absense of autocorrelation statistic for several lags, the
%     Jarque-Bera gaussianity test, and a standard ratio of variances test.
%
%   Arguments:
%     M            an object of type UComp created with UC
%     printScreen  print to screen or just return output table (true /
%                  false). Default true.
%
%   Value:
%     The same input object with the appropriate properties filled in, in
%     particular:
%       table  Estimation and validation table
%
%   Author: Diego J. Pedregal
%
%   Examples:
%     y = load_data("gdp");
%     y.gdp = log(y.gdp);
%     m1 = UC(y);
%     m1 = UCvalidate(m1);
%
%   See also UC, UCforecast, UCfilter, UCsmooth, UCdisturb, UCcomponents,
%   UChp.
arguments
    sys (1, 1) UComp
    options.printScreen = true
end
VERBOSE = sys.verbose;
sys.verbose = false;
sys = UCcommand("validate", sys);
sys.verbose = VERBOSE;
if options.printScreen
    catTable(sys.table);
end
end
