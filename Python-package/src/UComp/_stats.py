"""What the tools of UComp take from base R and its stats package, written
in Python: round(), quantile() of type 7, acf() with na.pass, Box.test()
(Ljung-Box), shapiro.test() (swilk.c), density() with bw.nrd0, var.test(),
and the formatting of numbers, matrices and data frames by print().
"""

import math
import warnings

import numpy as np

from ._errors import UCompError, UCompWarning


# ---- numbers ------------------------------------------------------------------------

def r_round(x, digits=0):
    """round(x, digits) of R (R >= 4.0.0): the nearest of the two candidates
    with that number of decimals, as Python's round() of a float; missing
    and infinite values are kept."""
    a = np.asarray(x, dtype=float)
    out = np.array([round(v, digits) if np.isfinite(v) else v for v in a.ravel()], dtype=float)
    out = out.reshape(a.shape)
    return out if out.ndim else float(out)


def quantile7(x, p):
    """quantile(x, p, na.rm = TRUE) of type 7 (the default) in R."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.full(np.shape(p), np.nan)
    return np.quantile(x, p)


def r_power(x, e):
    """x ^ e of R: NaN (no warning) for a negative x and a non-integer e."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return x ** e


# ---- autocorrelations and Ljung-Box -----------------------------------------------

def acf_na_pass(x, lag_max=None):
    """acf(x, lag.max, plot = FALSE, na.action = na.pass)$acf of R: x is
    demeaned without its missing values, and the sum of the complete pairs
    of each lag is divided by their number plus the lag. lag_max None is
    floor(10 * log10(n)), at most n - 1. Returns the autocorrelations of
    lags 0 to lag_max, the lags and n (missing values included)."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if lag_max is None:
        lag_max = math.floor(10 * math.log10(n))
    lag_max = min(lag_max, n - 1)
    x = x - np.nanmean(x)
    c = np.full(lag_max + 1, np.nan)
    for lag in range(lag_max + 1):
        pairs = x[lag:] * x[:n - lag]
        ok = ~np.isnan(pairs)
        if ok.any():
            c[lag] = pairs[ok].sum() / (ok.sum() + lag)
    r = np.clip(c / c[0], -1, 1)
    return r, np.arange(lag_max + 1), n


def box_test(x, lag, fitdf=0):
    """Box.test(x, lag, type = "Ljung-Box", fitdf) of R: the statistic and
    its p value, 1 - pchisq(statistic, lag - fitdf). With lag - fitdf < 0
    the p value is NaN, with the warning of R ("NaNs produced")."""
    from scipy.stats import chi2
    r, _, _ = acf_na_pass(x, lag)
    n = int(np.sum(~np.isnan(np.asarray(x, dtype=float))))
    obs = np.full(lag, np.nan)
    k = min(lag, r.size - 1)
    obs[:k] = r[1:k + 1]
    stat = float(n * (n + 2) * np.sum(obs ** 2 / (n - np.arange(1, lag + 1))))
    df = lag - fitdf
    if df < 0:
        warnings.warn("NaNs produced", UCompWarning, stacklevel=3)
        return stat, np.nan
    if np.isnan(stat):
        return stat, np.nan
    if df == 0:
        return stat, 0.0        # chi-square with 0 degrees of freedom: all at 0
    return stat, float(1 - chi2.cdf(stat, df))


# ---- Shapiro-Wilk -------------------------------------------------------------------

def shapiro_wilk(x):
    """shapiro.test(x) of R: the statistic W and its p value, with the
    algorithm AS R94 (Royston, 1995) of swilk.c, and the errors of R
    (fewer than 3 or more than 5000 values, all values identical).
    Missing values are removed."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    x = x[~np.isnan(x)]
    n = x.size
    if n < 3 or n > 5000:
        raise UCompError("sample size must be between 3 and 5000")
    rng = x[-1] - x[0]
    if rng < 1e-10:
        raise UCompError("all 'x' values are identical")
    if rng < 1:
        x = x / rng
    return _swilk(x)


def _poly(cc, nord, x):
    # poly() of swilk.c
    r = cc[0]
    if nord > 1:
        p = x * cc[nord - 1]
        for j in range(nord - 2, 0, -1):
            p = (p + cc[j]) * x
        r = r + p
    return r


def _swilk(x):
    # swilk.c of R, without censoring (n1 = n); a and m with 1-based indices
    from scipy.special import erfc
    from scipy.stats import norm
    g = [-2.273, .459]
    c1 = [0., .221157, -.147981, -2.07119, 4.434685, -2.706056]
    c2 = [0., .042981, -.293762, -1.752461, 5.682633, -3.582633]
    c3 = [.544, -.39978, .025054, -6.714e-4]
    c4 = [1.3822, -.77857, .062767, -.0020322]
    c5 = [-1.5861, -.31082, -.083751, .0038915]
    c6 = [-.4803, -.082676, .0030302]
    n = x.size
    nn2 = n // 2
    an = float(n)
    a = np.zeros(nn2 + 1)
    if n == 3:
        a[1] = math.sqrt(0.5)
    else:
        an25 = an + .25
        m = np.zeros(nn2 + 1)
        for i in range(1, nn2 + 1):
            m[i] = norm.ppf((i - .375) / an25)
        summ2 = 2 * np.sum(m[1:] ** 2)
        ssumm2 = math.sqrt(summ2)
        rsn = 1 / math.sqrt(an)
        a1 = _poly(c1, 6, rsn) - m[1] / ssumm2
        if n > 5:
            i1 = 3
            a2 = -m[2] / ssumm2 + _poly(c2, 6, rsn)
            fac = math.sqrt((summ2 - 2 * m[1] ** 2 - 2 * m[2] ** 2)
                            / (1 - 2 * a1 ** 2 - 2 * a2 ** 2))
            a[2] = a2
        else:
            i1 = 2
            fac = math.sqrt((summ2 - 2 * m[1] ** 2) / (1 - 2 * a1 ** 2))
        a[1] = a1
        for i in range(i1, nn2 + 1):
            a[i] = m[i] / (-fac)
    rng = x[n - 1] - x[0]
    xx = x[0] / rng
    sx = xx
    sa = -a[1]
    i = 1
    j = n - 1
    while i < n:
        xi = x[i] / rng
        sx += xi
        i += 1
        if i != j:
            sa += np.sign(i - j) * a[min(i, j)]
        j -= 1
    sa /= n
    sx /= n
    ssa = ssx = sax = 0.0
    j = n - 1
    for i in range(n):
        if i != j:
            asa = np.sign(i - j) * a[1 + min(i, j)] - sa
        else:
            asa = -sa
        xsx = x[i] / rng - sx
        ssa += asa * asa
        ssx += xsx * xsx
        sax += asa * xsx
        j -= 1
    ssassx = math.sqrt(ssa * ssx)
    w1 = (ssassx - sax) * (ssassx + sax) / (ssa * ssx)
    w = 1 - w1
    if n == 3:
        pi6 = 1.90985931710274
        stqr = 1.04719755119660
        pw = pi6 * (math.asin(math.sqrt(w)) - stqr)
        return float(w), float(max(pw, 0))
    y = math.log(w1)
    xx = math.log(an)
    if n <= 11:
        gamma = _poly(g, 2, an)
        if y >= gamma:
            return float(w), 1e-99
        y = -math.log(gamma - y)
        mm = _poly(c3, 4, an)
        s = math.exp(_poly(c4, 4, an))
    else:
        mm = _poly(c5, 4, xx)
        s = math.exp(_poly(c6, 3, xx))
    return float(w), float(0.5 * erfc((y - mm) / s / math.sqrt(2)))


# ---- density, var.test -----------------------------------------------------------

def density_r(data, lo_x, hi_x, n_user=512):
    """density(data, from = lo_x, to = hi_x, n = n_user) of R: Gaussian
    kernel, bandwidth bw.nrd0, linear binning on 2n points and convolution
    by FFT (the grid of old.coords = FALSE, the default since R 4.4.0).
    Returns the points and the density."""
    data = np.asarray(data, dtype=float)
    nx = data.size
    hi = np.std(data, ddof=1)
    q = quantile7(data, [0.25, 0.75])
    lo = min(hi, (q[1] - q[0]) / 1.34)
    if lo == 0:
        lo = hi
        if lo == 0:
            lo = abs(data[0])
            if lo == 0:
                lo = 1.0
    bw = 0.9 * lo * nx ** (-0.2)
    n = max(n_user, 512)
    if n > 512:
        n = 2 ** math.ceil(math.log2(n))
    lo = lo_x - 4 * bw
    up = hi_x + 4 * bw
    # BinDist
    y = np.zeros(2 * n)
    xdelta = (up - lo) / (n - 1)
    w = 1 / nx
    for d in data:
        xpos = (d - lo) / xdelta
        ix = math.floor(xpos)
        fx = xpos - ix
        if 0 <= ix <= n - 2:
            y[ix] += w * (1 - fx)
            y[ix + 1] += w * fx
        elif ix == -1:
            y[0] += w * fx
        elif ix == n - 1:
            y[ix] += w * (1 - fx)
    kords = np.linspace(0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)
    kords[n + 1:] = -kords[n - 1:0:-1]
    kords = np.exp(-0.5 * (kords / bw) ** 2) / (bw * math.sqrt(2 * math.pi))
    kords = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kords)))
    kords = np.maximum(0, np.real(kords[:n]))
    xords = np.linspace(lo, up, n)
    x = np.linspace(lo_x, hi_x, n_user)
    return x, np.interp(x, xords, kords)


def var_test(a, b):
    """var.test(a, b) of R (two-sided, ratio 1): F = var(a) / var(b) with
    the finite values, and its p value 2 * min(pf(F), 1 - pf(F))."""
    from scipy.stats import f
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    F = np.var(a, ddof=1) / np.var(b, ddof=1)
    p = float(f.cdf(F, a.size - 1, b.size - 1))
    return float(F), 2 * min(p, 1 - p)


# ---- printing as R -----------------------------------------------------------------

def _scientific(x, R):
    # scientific() of format.c: sign, decimal exponent and significant digits
    # of x rounded to R significant digits
    neg = x < 0
    alpha = abs(x)
    if alpha == 0:
        return neg, 0, 1, False
    kp = math.floor(math.log10(alpha)) - R + 1
    r_prec = alpha / 10.0 ** kp
    if r_prec < 10.0 ** (R - 1):
        r_prec *= 10
        kp -= 1
    a = math.floor(r_prec + 0.5)
    nsig = R
    for _ in range(R):
        a = a / 10
        if a == math.floor(a):
            nsig -= 1
        else:
            break
    if nsig == 0 and R > 0:
        nsig = 1
        kp += 1
    kpower = kp + R - 1
    rgt = min(max(R - kpower, 0), 22)
    fuzz = 0.5 / 10.0 ** rgt
    widens = 0 < kpower <= 22 and alpha < 10.0 ** kpower - fuzz
    return neg, kpower, nsig, widens


def _sci_string(x, d, e):
    # %.de with an exponent of at least e digits (two in C, as R prints them)
    mant, ex = ("%.*e" % (d, x)).split("e")
    ex = int(ex)
    return "%se%s%0*d" % (mant, "-" if ex < 0 else "+", max(e, 2), abs(ex))


def r_format(x, digits=7):
    """format(x, digits) of a numeric vector in R (formatReal in format.c):
    the values together, with ``digits`` significant digits for the one that
    needs most, the same decimals for all, in fixed notation unless the
    scientific one is narrower, right-justified to a common width. Missing
    values are "NA". Returns a list of strings."""
    x = np.asarray(x, dtype=float).ravel()
    fin = np.isfinite(x)
    neg = False
    mxsl = rgt = mxe = mxns = mxl = -math.inf
    mne = math.inf
    for v in x[fin]:
        isneg, kpower, nsig, widens = _scientific(float(v), digits)
        left = kpower + 1
        if widens:
            left -= 1
        sleft = isneg + max(left, 1)
        right = nsig - left
        neg = neg or isneg
        rgt = max(rgt, right)
        mxl = max(mxl, left)
        mxsl = max(mxsl, sleft)
        mxns = max(mxns, nsig)
        mxe = max(mxe, kpower)
        mne = min(mne, kpower)
    s = [""] * x.size
    if fin.any():
        if mxl < 0:
            mxsl = 1 + neg
        rgt = max(rgt, 0)
        wF = mxsl + rgt + (rgt != 0)
        e = 2 if mxe >= 100 or mne <= -99 else 1
        d = mxns - 1
        wE = neg + (d > 0) + d + 4 + e
        for i in np.flatnonzero(fin):
            s[i] = "%.*f" % (rgt, x[i]) if wF <= wE else _sci_string(x[i], d, e)
    for i in np.flatnonzero(~fin):
        s[i] = "NA" if np.isnan(x[i]) else ("Inf" if x[i] > 0 else "-Inf")
    w = max((len(v) for v in s), default=0)
    return [v.rjust(w) for v in s]


def r_print(cols, col_names, row_names):
    """Lines of print() of a matrix or data.frame in R with the columns
    ``cols`` (numeric columns are formatted with r_format, the others are
    printed as they are), the column names and the row names: a header with
    the column names right-justified, then one line per row, with its name
    left-justified and each value right-justified to the width of its
    column, separated by a space."""
    cells = []
    for c in cols:
        c = np.asarray(c)
        if np.issubdtype(c.dtype, np.number) or c.dtype == bool:
            cells.append(r_format(c))
        else:
            cells.append([str(v) for v in c.ravel()])
    row_names = [str(r) for r in row_names]
    wr = max((len(r) for r in row_names), default=0)
    header = " " * wr
    body = [r.ljust(wr) for r in row_names]
    for name, col in zip(col_names, cells):
        w = max([len(name)] + [len(v) for v in col])
        header += " " + name.rjust(w)
        body = [b + " " + v.rjust(w) for b, v in zip(body, col)]
    return [header] + body


def format_pval(p):
    """"= " + format.pval(p, digits = 4) of R, or "< 2.2e-16"."""
    if p < np.finfo(float).eps:
        return "< 2.2e-16"
    return "= " + r_format([p], 4)[0].strip()
