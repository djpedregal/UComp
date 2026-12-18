# make_reference.R -- reference results of UComp for its MATLAB version.
#
# Run from the root of the R package (the folder with DESCRIPTION):
#
#   Rscript reference/make_reference.R            # everything
#   Rscript reference/make_reference.R data ets   # some topics
#
# It loads the current code with devtools::load_all() (not the installed
# package) and writes, with save_ref() (ref_json.R):
#
#   reference/data/<name>.csv   the datasets of the package (date, value)
#   reference/<topic>_*.json    results that the MATLAB tests compare with
#
# Regenerate after any change in R/ or src/: a change in a reference file is
# a change of behaviour to be explained.

stopifnot(file.exists("DESCRIPTION"), dir.exists("reference"))
# Messages of R itself in English, whatever the language of the machine (the
# MATLAB version reproduces some of them)
Sys.setenv(LANGUAGE = "en")
suppressMessages(devtools::load_all(".", quiet = TRUE))
source("reference/ref_json.R")

topics <- commandArgs(trailingOnly = TRUE)
if (length(topics) == 0)
    topics <- c("data", "ets", "tets", "uc", "tools", "core")
ref <- function(x, name) save_ref(x, file.path("reference", paste0(name, ".json")))

# Error message of an expression (NULL if there is no error)
err_msg <- function(expr) tryCatch({expr; NULL}, error = function(e) conditionMessage(e))

# Start (year, period) and frequency of a ts, NULL otherwise
ts_info <- function(x) if (is.ts(x)) list(start = start(x), frequency = frequency(x)) else NULL

# Fields of an ETS object that the MATLAB version must reproduce
ets_ref <- function(m) {
    validated <- length(m$table) >= 3
    list(model = m$model, lambda = m$lambda, s = m$s, h = m$h,
         p = m$p, truep = m$truep, criteria = m$criteria,
         yFor = m$yFor, yForV = m$yForV, yForTime = ts_info(m$yFor),
         ySimulDim = dim(m$ySimul),
         comp = if (is.null(m$comp)) NULL else unclass(m$comp),
         compNames = colnames(m$comp), compTime = ts_info(m$comp),
         v = m$v,
         table = m$table,
         text = if (validated) capture.output(print(m)) else character(0))
}

# Fields of a TETS object (or of the ETS object that TETSsetup returns when no
# data is censored)
tets_ref <- function(m) c(ets_ref(m), list(class = class(m), Ymin = m$Ymin, Ymax = m$Ymax))

# ---- data -------------------------------------------------------------------
# One CSV per dataset: date (first day of the period, ISO) and value (exact)
if ("data" %in% topics) {
    dir.create("reference/data", showWarnings = FALSE)
    for (nm in c("airpas", "ch4", "gdp", "ipi", "OECDgdp", "sales", "USgdp")) {
        x <- get(nm)
        tt <- time(x)
        year <- floor(tt + 1e-8)
        month <- round((tt - year) * 12) + 1
        d <- data.frame(date = sprintf("%04d-%02d-01", year, month),
                        value = sprintf("%.17g", as.numeric(x)))
        names(d)[2] <- nm
        write.csv(d, file.path("reference/data", paste0(nm, ".csv")),
                  row.names = FALSE, quote = FALSE)
    }
    ref(lapply(list(airpas = airpas, ch4 = ch4, gdp = gdp, ipi = ipi, OECDgdp = OECDgdp,
                    sales = sales, USgdp = USgdp),
               function(x) list(y = as.numeric(x), start = start(x),
                                frequency = frequency(x))),
        "data")
}

# ---- ets --------------------------------------------------------------------
if ("ets" %in% topics) {
    # Examples of the help pages (log(gdp) and log(airpas) instead of
    # log(AirPassengers), which MATLAB does not have)
    ref(ets_ref(ETS(log(airpas))), "ets_default")
    ref(ets_ref(ETS(airpas, model = "MAM")), "ets_mam")
    ref(ets_ref(ETSforecast(log(gdp))), "ets_forecast")
    ref(ets_ref(ETSforecast(log(gdp), model = "A?A")), "ets_forecast_model")
    m0 <- ETSsetup(log(gdp))
    m1 <- ETSestim(m0)
    ref(list(setup = ets_ref(m0), estim = ets_ref(m1), validate = ets_ref(ETSvalidate(m1)),
             components = ets_ref(ETScomponents(m0))), "ets_steps")

    # Numeric vector: as.ts() gives frequency 1, s is given apart
    y <- as.numeric(airpas)[1:120]
    ref(ets_ref(ETS(y, s = 12, model = "MAM", h = 12)), "ets_numeric")

    # Annual series (ETSforecast: h = max(2 * s, 6))
    ya <- aggregate(USgdp, nfrequency = 1)
    ref(ets_ref(ETSforecast(ya)), "ets_annual")

    # Options
    ref(ets_ref(ETS(log(sales), model = "AAdA", forIntervals = TRUE)), "ets_forintervals")
    ref(ets_ref(ETS(airpas, model = "ANA", lambda = NULL)), "ets_boxcox")
    ref(ets_ref(ETS(log(gdp), criterion = "bic")), "ets_bic")
    ref(ets_ref(ETS(log(gdp), identAll = TRUE)), "ets_identall")
    ref(ets_ref(ETS(log(gdp), model = "AAN", armaIdent = TRUE)), "ets_armaident")
    ref(ets_ref(ETS(log(gdp), model = "AAdA", alphaL = c(0.1, 0.9), phiL = c(0.85, 0.95),
                    p0 = c(0.5, 0.05, 0.9, 0.1))), "ets_limits")

    # Inputs: a step from observation 150 (matrix with future values) and a
    # trend (vector with future values)
    ys <- log(sales)
    n <- length(ys)
    u1 <- matrix(as.numeric(seq_len(n + 24) >= 150), ncol = 1)
    u2 <- seq_len(n + 12) / 100
    ref(list(matrix = ets_ref(ETS(ys, u = u1, model = "ANA")),
             vector = ets_ref(ETS(ys, u = u2, model = "ANA")),
             both = ets_ref(ETS(ys, u = cbind(u1[1:(n + 12)], u2), model = "AAA"))),
        "ets_inputs")

    # Missing values (DESIGN.md, decision 17)
    yna <- window(airpas, end = c(1978, 12))
    yna[50:55] <- NA
    ref(list(mam = ets_ref(ETS(yna, model = "MAM")), auto = ets_ref(ETS(yna))), "ets_missing")

    # Very short series: Holt-Winters (decision 24) and too few data for seasonality
    ys5 <- window(ya, end = 1954)
    ref(list(auto = ets_ref(ETS(ys5)), aan = ets_ref(ETS(ys5, model = "AAN")),
             short_seasonal = ets_ref(ETS(window(log(airpas), end = c(1970, 3)), model = "AAA"))),
        "ets_short")

    # Bootstrap: only the size of the simulations and their mean (another RNG
    # in MATLAB)
    set.seed(1)
    mb <- ETS(log(gdp), model = "AAN", bootstrap = TRUE, nSimul = 2000)
    ref(c(ets_ref(mb), list(simulMean = rowMeans(mb$ySimul))), "ets_bootstrap")

    # Errors
    ref(list(model = err_msg(ETS(airpas, model = "MXM")),
             alphaL = err_msg(ETSsetup(airpas, alphaL = c(0.5, 0.2))),
             betaL = err_msg(ETSsetup(airpas, betaL = c(0.5, 0.2))),
             gammaL = err_msg(ETSsetup(airpas, gammaL = c(0.5, 0.2))),
             phiL = err_msg(ETSsetup(airpas, phiL = c(0.9, 0.8))),
             period = err_msg(ETSsetup(airpas, s = 52)),
             negative = err_msg(ETS(airpas - 1000, model = "MNN")),
             tooshort = err_msg(ETS(ys5, model = "AAN", u = 1:10))),
        "ets_errors")
}

# ---- tets -------------------------------------------------------------------
if ("tets" %in% topics) {
    # Censored series: the data are clipped at the limits, as in the TETS test
    # of DESIGN.md (decision 14). TETSsetup returns an ETS object when no
    # observation is at a limit (min(y - Ymin) != 0 and min(Ymax - y) != 0).
    q <- as.numeric(quantile(airpas, 0.15))
    hi <- as.numeric(quantile(airpas, 0.9))
    ylo <- pmax(airpas, q)
    ylh <- pmin(ylo, hi)
    lg <- log(gdp)
    qg <- as.numeric(quantile(lg, 0.15))
    glo <- pmax(lg, qg)

    # Examples of the help pages: nothing censored, so they are ETS objects
    ref(tets_ref(TETS(log(airpas))), "tets_default")
    ref(tets_ref(TETSforecast(log(gdp))), "tets_forecast")

    # Censored from below, and from below and above. Not used, because they
    # are ill-conditioned (R and MATLAB stop at different points with the
    # same likelihood, or at different local optima: MATLAB/DESIGN.md):
    # AAA of ylo and ylh, the identification of ylh (MAdM: the scale between
    # level and seasonal is not identified), and ANA of ylo and ylh (additive
    # seasonality in a multiplicative series: other MATLAB releases stop at
    # other local optima, -4683.8 and -4675.3 for -4647.7 in R). The fixed
    # models are ANM of ylo and MNM of ylh, whose optimum does not move when
    # the series is perturbed (relative 1e-10)
    li <- log(ipi)
    qi <- as.numeric(quantile(li, 0.15))
    hii <- as.numeric(quantile(li, 0.9))
    ref(list(auto = tets_ref(TETS(ylo, Ymin = q)),
             anm = tets_ref(TETS(ylo, model = "ANM", Ymin = q))), "tets_lower")
    ref(list(auto = tets_ref(TETS(pmin(pmax(li, qi), hii), Ymin = qi, Ymax = hii)),
             mnm = tets_ref(TETS(ylh, model = "MNM", Ymin = q, Ymax = hi))), "tets_both")

    # TETSsetup, then TETSestim, TETSvalidate and TETScomponents one by one,
    # and TETSforecast
    m0 <- TETSsetup(glo, Ymin = qg)
    m1 <- TETSestim(m0)
    ref(list(setup = tets_ref(m0), estim = tets_ref(m1), validate = tets_ref(TETSvalidate(m1)),
             components = tets_ref(TETScomponents(m0)),
             forecast = tets_ref(TETSforecast(glo, Ymin = qg)),
             setup_ets = tets_ref(TETSsetup(log(airpas), model = "?AA"))), "tets_steps")

    # Numeric vector with s and a time-varying lower limit (higher in the
    # second half of the sample)
    nh <- length(lg) %/% 2
    ymin <- c(rep(qg, nh), rep(qg + 0.2, length(lg) - nh))
    yv <- pmax(as.numeric(lg), ymin)
    ref(tets_ref(TETS(yv, s = 4, h = 8, Ymin = ymin)), "tets_numeric")

    # Options
    ref(list(forintervals = tets_ref(TETS(glo, model = "AAdA", Ymin = qg, forIntervals = TRUE)),
             bic = tets_ref(TETS(glo, Ymin = qg, criterion = "bic")),
             limits = tets_ref(TETS(glo, model = "AAN", Ymin = qg, alphaL = c(0.1, 0.9),
                                    p0 = c(0.5, 0.05, 0.9, 0.1, 0.01)))),
        "tets_options")

    # Inputs: a step from observation 100 with future values (ANA of log(sales)
    # with a step stops with another message in MATLAB)
    u1 <- matrix(as.numeric(seq_len(length(lg) + 8) >= 100), ncol = 1)
    ref(tets_ref(TETS(glo, u = u1, model = "ANA", Ymin = qg)), "tets_inputs")

    # Missing values
    yna <- glo
    yna[50:55] <- NA
    ref(tets_ref(TETS(yna, model = "AAdA", Ymin = qg)), "tets_missing")

    # Bootstrap: only the size of the simulations and their mean (another RNG
    # in MATLAB). In TETSc (src/UCompC.cpp), yFor is one simulated path and
    # yForV is 0: the mean and variance of the simulations are not copied back
    # (MATLAB/DESIGN.md, "Posibles errores de R")
    set.seed(1)
    mb <- TETS(glo, model = "AAN", Ymin = qg, bootstrap = TRUE, nSimul = 2000)
    ref(c(tets_ref(mb), list(simulMean = rowMeans(mb$ySimul))), "tets_bootstrap")

    # Errors
    n <- length(ylo)
    ya <- aggregate(USgdp, nfrequency = 1)
    y5 <- window(ya, end = 1954)
    ref(list(alphaL = err_msg(TETSsetup(ylo, alphaL = c(0.5, 0.2), Ymin = q)),
             nanYmin = err_msg(TETS(ylo, Ymin = c(NA, rep(q, n - 1)))),
             nanYmax = err_msg(TETS(ylh, Ymin = q, Ymax = c(NA, rep(hi, n - 1)))),
             sizeYmin = err_msg(TETS(ylo, Ymin = rep(q, 2))),
             limits = err_msg(TETS(ylo, Ymin = q, Ymax = q)),
             p0 = err_msg(TETS(ylo, model = "AAA", Ymin = q, p0 = c(0.5, 0.05, 0.1))),
             short = err_msg(TETS(y5, model = "AAN", Ymin = min(y5))),
             n = n),
        "tets_errors")
}

# ---- uc ---------------------------------------------------------------------
# Every field of a UComp object, with the start and frequency of its ts fields,
# and the printed table (print() validates again, as in R)
uc_ref <- function(m, text = TRUE) {
    fields <- unclass(m)
    list(fields = fields, names = names(fields),
         times = lapply(fields, ts_info),
         colnames = lapply(fields, function(x) if (is.matrix(x)) colnames(x) else NULL),
         rownames = lapply(fields, function(x) if (is.matrix(x)) rownames(x) else NULL),
         vnames = lapply(fields, function(x) if (is.matrix(x) || is.list(x)) NULL else names(x)),
         text = if (text && m$model != "error") capture.output(print(m)) else character(0))
}

if ("uc" %in% topics) {
    la <- log(airpas)
    t0 <- proc.time()[3]
    tm <- function(label) {cat(sprintf("%-20s %6.1f s\n", label, proc.time()[3] - t0)); t0 <<- proc.time()[3]}

    # Examples of the help pages (log(airpas) instead of log(AirPassengers))
    ref(uc_ref(UC(la)), "uc_default"); tm("default")
    # The help example is llt/different/arma(0,0): R and MATLAB stop at different
    # local optima (40.14 and 40.43), so rw/different/arma(0,0) is used instead
    ref(uc_ref(UC(la, model = "rw/different/arma(0,0)")), "uc_model"); tm("model")
    # Forecast, steps, methods and tsdiag: rw/equal/arma(0,0) of log(ipi), with
    # every variance far from the zero-variance rule of quasiNewtonBSM (score
    # below -10): level 1.92e-4 (|T| 5.65), seasonal 1.57e-6 (score -6.68),
    # irregular concentrated out; p moves at most 1.5e-4 when the series is
    # perturbed (relative 1e-8 and 1e-6). Not log(airpas): llt/equal/arma(0,0)
    # has its slope variance going to zero on a flat likelihood (39.49 for
    # 40.14 in other MATLAB releases), and in rw/equal/arma(0,0) the irregular
    # is not identified (4.1e-8, |T| 0.0000, score -8.5): p moved up to 1.0
    # with those perturbations, and the macOS arm64 wheel of Python crossed -10
    # and removed the irregular
    li <- log(ipi)
    ref(list(forecast = uc_ref(UCforecast(li, model = "rw/equal/arma(0,0)"))), "uc_forecast"); tm("forecast")

    # UCsetup, then each verb on the estimated model
    m0 <- UCsetup(li, model = "rw/equal/arma(0,0)")
    m1 <- UCestim(m0)
    ref(list(setup = uc_ref(m0, FALSE), estim = uc_ref(m1, FALSE),
             validate = uc_ref(UCvalidate(m1, FALSE), FALSE),
             components = uc_ref(UCcomponents(m1), FALSE),
             filter = uc_ref(UCfilter(m1), FALSE),
             smooth = uc_ref(UCsmooth(m1), FALSE),
             disturb = uc_ref(UCdisturb(m1), FALSE),
             validate_text = capture.output(invisible(UCvalidate(m1)))), "uc_steps"); tm("steps")

    # Methods
    mu <- UC(li, model = "rw/equal/arma(0,0)")
    ll <- logLik(mu)
    ref(list(logLik = as.numeric(ll), df = attr(ll, "df"), nobs = attr(ll, "nobs"),
             AIC = AIC(mu), BIC = BIC(mu), coef = coef(mu), coef_estim = coef(m1),
             residuals = residuals(mu), residuals_estim = residuals(m1),
             fitted = fitted(mu), fitted_estim = err_msg(fitted(m1)),
             predict = predict(mu), predictTime = ts_info(predict(mu)),
             predict_level = predict(mu, level = 0.8), predict_h = predict(mu, n.ahead = 6),
             predict_new = predict(mu, newdata = window(li, end = c(2010, 12))),
             predict_newTime = ts_info(predict(mu, newdata = window(li, end = c(2010, 12))))),
        "uc_methods"); tm("methods")

    # tsdiag: the numbers of its plots (an object of UCestim, whose u is a
    # matrix of zeros; with u NULL, R stops: "argument is of length zero")
    vf <- UCfilter(m1)$v
    pdf(NULL)
    ref(list(acf = as.numeric(acf(vf, plot = FALSE, na.action = na.pass)$acf),
             pval = sapply(1:10, function(i) Box.test(vf, i, type = "Ljung-Box")$p.value),
             pval5 = sapply(1:5, function(i) Box.test(vf, i, type = "Ljung-Box")$p.value),
             estim = tryCatch({tsdiag(m1); "ok"}, error = function(e) conditionMessage(e)),
             uc = tryCatch({tsdiag(mu); "ok"}, error = function(e) "error")), "uc_tsdiag")
    invisible(dev.off()); tm("tsdiag")

    # Numeric vector with periods (seas is 1: frequency() of a vector)
    yv <- as.numeric(la)[1:120]
    ref(uc_ref(UC(yv, model = "llt/equal/arma(0,0)", h = 12, periods = 12 / (1:6))), "uc_numeric"); tm("numeric")

    # UCdisturb of a numeric vector: R builds eta with the number of states
    # (13) instead of the number of disturbances (2), recycling them with a
    # warning (MATLAB/DESIGN.md, "Posibles errores de R")
    md <- UCsetup(yv, model = "llt/equal/arma(0,0)", periods = 12 / (1:6))
    wn <- character(0)
    dn <- withCallingHandlers(UCdisturb(md), warning = function(w) {
        wn <<- c(wn, conditionMessage(w)); invokeRestart("muffleWarning")})
    ref(list(eta = dn$eta, eps = dn$eps, warning = wn), "uc_disturb_numeric"); tm("disturb numeric")

    # Annual series (periods = 1), with a fixed model: the identification
    # (dt/none/none/none in R) chooses dt/none/none/arma(0,0) in other MATLAB
    # releases (167.42 for 166.60), and llt/none/none does not move when
    # the series is perturbed (relative 1e-10); rw/none/arma(0,0) neither, but
    # with a single state R returns a and P as matrices without ts, and in
    # llt/none/arma(0,0) the irregular variance is on its bound (0 in MATLAB)
    ref(uc_ref(UC(log(aggregate(USgdp, nfrequency = 1)), model = "llt/none/none")), "uc_annual"); tm("annual")

    # Inputs: a step from observation 150 with future values (h from u)
    ls <- log(sales)
    u1 <- matrix(as.numeric(seq_len(length(ls) + 12) >= 150), ncol = 1)
    ref(uc_ref(UC(ls, u = u1, model = "llt/equal/arma(0,0)")), "uc_inputs"); tm("inputs")

    # Missing values at the start (the results start at the first observation)
    # and in the middle
    yna <- window(la, end = c(2010, 12))
    yna[c(1:5, 100:105)] <- NA
    ref(uc_ref(UC(yna, model = "llt/equal/arma(0,0)")), "uc_missing"); tm("missing")

    # Options
    ref(list(boxcox = uc_ref(UC(window(airpas, end = c(2010, 12)), model = "llt/equal/arma(0,0)",
                                lambda = NULL)),
             cycle = uc_ref(UC(log(USgdp), model = "llt/-20/none/arma(0,0)")),
             outlier = uc_ref(UC(yna, model = "llt/equal/arma(0,0)", outlier = 4)),
             # log(gdp) with llt/equal/? ends in another optimum in MATLAB R2026b
             # with the MEX of R2022b (224.00 for 224.36); log(ipi) with
             # rw/equal/? (arma(1,1)) does not move when the series is perturbed
             arma = uc_ref(UC(log(ipi), model = "rw/equal/?", arma = TRUE)),
             # log(gdp) stops with "Gradient convergence" in R and "Function
             # convergence" in MATLAB at the same optimum: log(USgdp) instead
             bic = uc_ref(UC(log(USgdp), criterion = "bic")),
             stepwise = uc_ref(UC(log(gdp), stepwise = TRUE, tTest = TRUE)),
             trendOptions = uc_ref(UC(log(gdp), trendOptions = "rw/llt"))), "uc_options"); tm("options")

    # UChp: lambda is not used (MATLAB/DESIGN.md, "Posibles errores de R")
    h1 <- UChp(USgdp)
    ref(list(hp = as.numeric(h1), time = ts_info(h1),
             same = isTRUE(all.equal(h1, UChp(USgdp, lambda = 100)))), "uc_hp"); tm("hp")

    # Errors
    txt <- capture.output(me <- UC(la, model = "xxx/equal/arma(0,0)"))
    yshort <- la
    yshort[seq(1, length(la), by = 10)] <- NA
    ref(list(periods = err_msg(UCsetup(as.numeric(la))),
             consecutive = err_msg(UCsetup(yshort)),
             model = me$model, model_text = txt,
             print = err_msg(print(me)),
             estim = err_msg(UCestim(me)),
             getp0 = err_msg(getp0(la, model = "llt/equal/arma(0,0)")),
             getp0_ask = err_msg(getp0(la, model = "llt/?/arma(0,0)"))), "uc_errors"); tm("errors")
}

# ---- tools -------------------------------------------------------------------
# Box-Cox, Accuracy, slide, plotSlide and the diagnostic tools. The numbers that
# the diagnostic tools only plot are taken from the ggplot objects
# (ggplot_build), so the MATLAB tests can check what MATLAB plots.
if ("tools" %in% topics) {
    t0 <- proc.time()[3]
    tm <- function(label) {cat(sprintf("%-20s %6.1f s\n", label, proc.time()[3] - t0)); t0 <<- proc.time()[3]}
    layer <- function(p, k) ggplot2::ggplot_build(p)$data[[k]]
    pdf(NULL)

    # Box-Cox
    ya <- as.numeric(airpas)
    bc <- lapply(c(0, 0.5, 1, 1.005, -0.5, 5e-5), function(l)
        list(lambda = l, bc = box.cox(ya, l), inv = inv.box.cox(box.cox(ya, l), l)))
    aux <- lapply(c(0.01, 0.5, 0.99, -0.3), function(l) list(lambda = l, y = auxInvBoxCox(log(ya), l)))
    v <- log(ya[1:24])
    ref(list(boxcox = bc, aux = aux,
             vector = invBoxCox(v, rep(0.01, 24), 0.5),
             vector_const = invBoxCox(v, seq(0.01, 0.24, 0.01), 0, const = 1.5),
             ts = invBoxCox(ts(v, start = c(1969, 1), frequency = 12), rep(0.01, 24), 0.5)),
        "tools_boxcox"); tm("boxcox")

    # Accuracy: forecasts that do not need an optimizer (seasonal naive, naive,
    # mean) of the last 24 months of airpas, from a ts matrix with names
    yt <- window(airpas, end = c(2020, 12))
    fc <- function(y, h) {
        n <- length(y)
        cbind(snaive = y[n - 12 + ((0:(h - 1)) %% 12) + 1], naive = rep(y[n], h), mean = rep(mean(y), h))
    }
    pyt <- ts(fc(yt, 24), start = c(2021, 1), frequency = 12)
    sdt <- ts(cbind(snaive = sqrt(1:24) * 40, naive = sqrt(1:24) * 50, mean = rep(100, 24)),
              start = c(2021, 1), frequency = 12)
    # three series: h x methods x series, and y n x series
    Y3 <- cbind(as.numeric(airpas)[1:120], as.numeric(USgdp)[1:120], as.numeric(ipi)[1:120])
    P3 <- array(NA, c(12, 3, 3))
    S3 <- P3
    for (k in 1:3) {
        P3[, , k] <- fc(Y3[1:108, k], 12)
        S3[, , k] <- abs(P3[, , k]) * 0.05 * k
    }
    dimnames(P3)[[2]] <- c("snaive", "naive", "mean")
    Y3na <- Y3
    Y3na[115, 2] <- NA
    ref(list(ts = Accuracy(pyt, airpas), ts_names = dimnames(Accuracy(pyt, airpas, sdt)),
             ts_one = Accuracy(pyt[, "snaive", drop = FALSE], airpas),
             nOnlyH_names = colnames(Accuracy(P3, Y3[109:120, ], s = 12)),
             ts_std = Accuracy(pyt, airpas, sdt),
             ts_std80 = Accuracy(pyt, airpas, sdt, pval = 80),
             ts_s4 = Accuracy(pyt, airpas, s = 4),
             ts_median = Accuracy(pyt, airpas, sdt, collectFun = median),
             short = Accuracy(window(pyt, end = c(2021, 6)), airpas, window(sdt, end = c(2021, 6))),
             cutY = Accuracy(pyt, window(airpas, end = c(2022, 3))),
             array = Accuracy(P3, Y3, S3, s = 12),
             array_median = Accuracy(P3, Y3, S3, s = 12, collectFun = median),
             array_na = Accuracy(P3, Y3na, S3, s = 12),
             nOnlyH = Accuracy(P3, Y3[109:120, ], s = 12),
             err_pval = err_msg(Accuracy(pyt, airpas, sdt, pval = 100)),
             err_std = err_msg(Accuracy(pyt, airpas, sdt[, 1:2])),
             err_dates = err_msg(Accuracy(ts(fc(yt, 12), start = c(2030, 1), frequency = 12), airpas)),
             err_vector = err_msg(Accuracy(as.numeric(pyt[, 1]), as.numeric(airpas))),
             err_short = err_msg(Accuracy(P3, Y3[110:120, ], s = 12))),
        "tools_accuracy"); tm("accuracy")

    # slide and plotSlide (forecasts that do not need an optimizer). As in R,
    # the series of a list have the same length (the result is one array) and
    # a forecFun for series fails with a list (if not, slide takes the list as
    # data: MATLAB/DESIGN.md, "Posibles errores de R")
    ff <- function(y, h) {
        stopifnot(is.numeric(y))
        cbind(mean = rep(mean(y), h), naive = rep(tail(y, 1), h))
    }
    # a forecFun for lists: the series and a constant to add
    fl <- function(x, h) cbind(mean = rep(mean(x[[1]]) + x[[2]], h), naive = rep(tail(x[[1]], 1) + x[[2]], h))
    ef <- function(f, y) f - tail(as.numeric(y), length(f))
    b <- log(airpas) * 100
    y2 <- ts(cbind(as.numeric(airpas), as.numeric(b)), start = start(airpas), frequency = 12)
    s1 <- slide(airpas, 600, ff, h = 6)
    s2 <- slide(y2, 600, ff, h = 6, step = 2)
    s3 <- slide(list(airpas, b), 600, ff, h = 12, step = 3)
    ll <- list(list(airpas, 10), list(b, -5))
    ref(list(vector = s1, methods = dimnames(s1)[[3]],
             step = slide(airpas, 600, ff, h = 6, step = 2),
             window = slide(airpas, 600, ff, h = 6, window = 24),
             numeric = slide(as.numeric(airpas), 600, ff, h = 6),
             matrix = s2, list = s3,
             listlist = slide(ll, 600, fl, h = 12, step = 3),
             plot_vector = plotSlide(s1, airpas, 600, 1, ef),
             plot_matrix = plotSlide(s2, y2, 600, 2, ef),
             plot_list = plotSlide(s3, list(airpas, b), 600, 3, ef, collectFun = median),
             plot_listlist = plotSlide(s3, ll, 600, 3, ef)),
        "tools_slide"); tm("slide")

    # Diagnostic tools
    yn <- log(airpas)
    yn[c(1:3, 50, 51, 140:144)] <- NA
    shap <- function(x) {t <- shapiro.test(x); c(W = unname(t$statistic), p = t$p.value)}
    set.seed(3)
    xs <- list(n3 = c(1.2, 0.4, 2.9), n5 = rnorm(5), n11 = rexp(11), n12 = rnorm(12),
               n20 = rnorm(20) / 100, n200 = rt(200, 3), airpas = as.numeric(airpas))
    ref(xs, "tools_samples")
    gt <- gaussTest(airpas, TRUE)
    gtn <- gaussTest(yn, TRUE)
    acp <- plotAcfPacf(ident(airpas, runFromTests = TRUE)$SACF, ident(airpas, runFromTests = TRUE)$SPACF,
                       12, 144, TRUE)
    lb <- function(p) {d <- layer(p, 2); list(x = d$x, y = d$y)}
    cs <- cusum(airpas, TRUE)
    csn <- cusum(yn, TRUE)
    m <- ETS(log(gdp), model = "AAN")
    ref(list(sumStats = sumStats(airpas), sumStats_na = sumStats(yn),
             sumStats_dec = sumStats(as.numeric(airpas), decimals = 2),
             sumStats_text = capture.output(print(sumStats(airpas))),
             ident = ident(airpas, runFromTests = TRUE),
             ident_na = ident(yn, runFromTests = TRUE),
             ident_par = suppressWarnings(ident(as.numeric(airpas), 10, nPar = 2, runFromTests = TRUE)),
             # one coefficient (the PACF loop ran over 1:0 before the fix)
             ident_one = ident(as.numeric(log(airpas))[1:40], nCoef = 1, runFromTests = TRUE),
             ident_text = capture.output(print(ident(airpas, runFromTests = TRUE))),
             shapiro = lapply(xs, shap), shapiro_text = capture.output(print(gt[[3]])),
             shapiro_na = shap(as.numeric(yn)),
             shapiro_small = err_msg(gaussTest(c(1, 2))),
             shapiro_equal = err_msg(gaussTest(rep(3, 10))),
             hist = layer(gt[[1]], 1)[, c("xmin", "xmax", "density")],
             dens = layer(gt[[1]], 2)[, c("x", "y")],
             normal = layer(gt[[1]], 3)[, c("x", "y")],
             qq = layer(gt[[2]], 1)[, c("x", "y")],
             qqline = layer(gt[[2]], 2)[, c("x", "y")],
             hist_na = layer(gtn[[1]], 1)[, c("xmin", "xmax", "density")],
             acf_plot = lb(acp[[1]]), pacf_plot = lb(acp[[2]]),
             acf_seas = layer(acp[[1]], 5)[, c("x", "y")],
             cusum = layer(cs[[1]], 1)$y, cusum_band = layer(cs[[1]], 2)$y,
             cusumsq = layer(cs[[2]], 1)$y, cusumsq_band = layer(cs[[2]], 2)$y,
             cusum_na = layer(csn[[1]], 1)$y, cusumsq_na = layer(csn[[2]], 1)$y,
             varTest = varTest(airpas), varTest_parts = varTest(airpas, 0.25),
             varTest_na = varTest(yn), varTest_text = capture.output(print(varTest(airpas))),
             tests = tests(airpas),
             tests_ncoef = tests(as.numeric(airpas), nCoef = 10, nPar = 1),
             tests_na = tests(yn),
             tests_short = tests(ts(c(5.1, 4.8, 5.6, 5.9, 6.3, 6.1, 6.8), start = 2000)),
             tests_model = tests(m),
             tests_model_s = tests(m, avoid = 4)),
        "tools_diag"); tm("diagnostics")
    invisible(dev.off())
}

# ---- core -------------------------------------------------------------------
# Direct calls to the C++ core (ETSc, TETSc and UCompC), for the first phase of
# a new front end (Python): the exact arguments that the R functions pass to
# the core and what it returns, captured by wrapping the three functions in the
# namespace while an R function runs. Well-conditioned cases only.
if ("core" %in% topics) {
    capture <- function(fun, expr) {
        ns <- asNamespace("UComp")
        orig <- get(fun, envir = ns)
        calls <- list()
        wrapper <- function(...) {
            out <- orig(...)
            calls[[length(calls) + 1]] <<- list(args = list(...), out = out)
            out
        }
        unlockBinding(fun, ns)
        assign(fun, wrapper, envir = ns)
        on.exit({assign(fun, orig, envir = ns); lockBinding(fun, ns)})
        force(expr)
        calls[[length(calls)]]   # the last call
    }
    q <- as.numeric(quantile(airpas, 0.15))
    ref(list(
        ets_mam = capture("ETSc", ETSvalidate(ETSsetup(airpas, model = "MAM"))),
        ets_ident = capture("ETSc", ETSvalidate(ETSsetup(log(gdp)))),
        ets_components = capture("ETSc", ETScomponents(ETSsetup(airpas, model = "MAM"))),
        ets_error = capture("ETSc", err_msg(ETSestim(ETSsetup(airpas, model = "MXM")))),
        tets_mnm = capture("TETSc", TETSvalidate(TETSsetup(pmax(airpas, q), model = "MNM", Ymin = q))),
        # log(ipi) and not log(airpas): with airpas the irregular variance ends at
        # 4e-8, next to its bound, and with another BLAS (macOS) at 0, which adds a
        # line to the table; with ipi all the variances are inside (0.20, 1.6e-3, 1)
        uc_rw = capture("UCompC", UC(log(ipi), model = "rw/equal/arma(0,0)"))),
        "core_calls")
}
