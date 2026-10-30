### gamlss_main.py
import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.rinterface_lib import callbacks
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from IPython.display import display, Image
import logging
import traceback
import sys
import pickle
import os
import re
import gc
import warnings
import uuid
import weakref
import contextlib

rpy2_logger.setLevel(logging.ERROR)   # suppress noisy R output during loading
gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')
rpy2_logger.setLevel(logging.WARNING)  # restore to Python's default


# =============================================================================
# Formula compatibility checks (pb()/pvc() by= pitfalls)
# =============================================================================
# Static (text-only) checks on GAMLSS R formula strings, run by Gamlss.fit()
# before the formula is ever sent to R. Pure text analysis -- never evaluates
# or executes R code -- looking for two confirmed GAMLSS smoother issues:
#
# 1. pb(x, by=...) -- pb() has no `by` parameter. Traced against the actual
#    CRAN source (R/pb.R): pb()'s only use of its own `...` is to build
#    control=pb.control(...), and pb.control()'s own `...` is captured but
#    never read anywhere in its body. So `by=` is silently discarded -- no
#    error, no warning from R itself -- and pb() fits ONE shared smooth
#    curve, not a separate curve per group. pvc(x, by=...) is the smoother
#    GAMLSS actually designed for factor-varying (by-group) smooths.
#
# 2. pvc(x, by=..., df=<fixed>) -- combining a factor `by=` with a fixed
#    `df=` hits a confirmed GAMLSS 5.4-22 bug: predict_all() on new data
#    raises "$ operator is invalid for atomic vectors", because the
#    fixed-df fitting branch (regpenByFactor()) returns one combined
#    fit$beta spanning all factor levels, while the native prediction
#    branch assumes a per-level list (fit[[i]]$beta) -- the shape only the
#    automatic ML branch produces. See the "PVC fixed-structure
#    prediction patch" section below in this file for the full diagnosis
#    and the process-local runtime patch that fixes prediction for models
#    already fit this way.
#
# Both checks are deliberately warnings, not hard blocks: a pvc(by=, df=)
# model can still be predicted on successfully once the patch below runs,
# and there's no reason to prevent someone who already knows about it from
# fitting the model.
# =============================================================================

def _find_matching_paren(s, open_idx):
    """Given a string and the index of an opening '(', return the index of
    its matching ')', or -1 if the parentheses are unbalanced from that point."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == '(':
            depth += 1
        elif s[i] == ')':
            depth -= 1
            if depth == 0:
                return i
    return -1


def _split_top_level_args(arg_str):
    """Split an argument string on commas that are NOT inside nested
    parentheses, e.g. 'age, by = as.factor(sex), df = 4' ->
    ['age', ' by = as.factor(sex)', ' df = 4']."""
    args = []
    depth = 0
    current = []
    for ch in arg_str:
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            args.append(''.join(current))
            current = []
        else:
            current.append(ch)
    if current:
        args.append(''.join(current))
    return args


def _find_calls(r_code, fn_name):
    """Find every call to fn_name(...) in r_code (as plain text -- this does
    NOT evaluate R), returning a list of the raw argument-list strings
    (everything between the outermost matching parentheses)."""
    calls = []
    pattern = re.compile(r'\b' + re.escape(fn_name) + r'\s*\(')
    for m in pattern.finditer(r_code):
        open_idx = m.end() - 1
        close_idx = _find_matching_paren(r_code, open_idx)
        if close_idx == -1:
            continue  # unbalanced parens -- leave it to R to report the syntax error
        calls.append(r_code[open_idx + 1:close_idx])
    return calls


def _has_top_level_arg(top_level_args, arg_name):
    return any(re.match(r'\s*' + re.escape(arg_name) + r'\s*=', a) for a in top_level_args)


def check_formula_compatibility(r_code):
    """
    Scan an R formula/model string for the two known smoother pitfalls above.
    Pure text analysis -- does not require R and never executes anything.

    Returns a list of human-readable warning strings (empty if nothing found).
    """
    found = []

    for args in _find_calls(r_code, 'pb'):
        top_level_args = _split_top_level_args(args)
        if _has_top_level_arg(top_level_args, 'by'):
            found.append(
                "pb(...) call includes 'by=', but pb() has no `by` parameter -- "
                "it is silently discarded, so this fits ONE shared smooth curve "
                "instead of a separate curve per group. Use pvc(x, by=...) "
                "instead for factor-varying smooths. "
                f"Offending call: pb({args.strip()})"
            )

    for args in _find_calls(r_code, 'pvc'):
        top_level_args = _split_top_level_args(args)
        has_by = _has_top_level_arg(top_level_args, 'by')
        has_fixed_df = any(
            re.match(r'\s*df\s*=\s*(?!NULL\b)\S', a) for a in top_level_args
        )
        if has_by and has_fixed_df:
            found.append(
                "pvc(...) call combines 'by=' with a fixed 'df=' -- this hits a "
                "known GAMLSS 5.4-22 bug where predict_all() on new data raises "
                '"$ operator is invalid for atomic vectors". Fitting will succeed, '
                "but predicting from this model will fail unless the compatibility "
                "patch is applied automatically by predict_all() -- see the "
                "'PVC fixed-structure prediction patch' section in gamlss_main.py. "
                f"Offending call: pvc({args.strip()})"
            )

    return found


# =============================================================================
# Column checks (run by Gamlss.fit() before anything is fitted)
# =============================================================================
# A typo in x_vals, or a formula variable that is not in x_vals, used to fit
# fine and only failed later, in predict_all()/z_score()/centiles(), which pass
# only the x_vals columns to R. fit() now stops on both before fitting.
# Check-only mode (_fit_check_only) runs the same checks and stops before the
# fit, so model_utils can check every model of a run before fitting any.

# Variables of the formula arguments of every gamlss() call in the code. The code
# is only parsed, never evaluated; a formula given as an R object (not a literal
# ~ formula) is skipped, and code R cannot parse gives nothing (fit reports it).
_FORMULA_VARS_R = '''function(code) tryCatch({
    out <- character(0)
    walk <- function(x) {
        if (!is.call(x)) return(invisible(NULL))
        if (identical(x[[1]], as.name("gamlss"))) {
            mc <- match.call(gamlss::gamlss, x)
            for (a in c("formula", "sigma.formula", "nu.formula", "tau.formula")) {
                f <- mc[[a]]
                if (is.call(f) && identical(f[[1]], as.name("~"))) out <<- c(out, all.vars(f))
            }
        }
        for (i in seq_along(x)[-1]) if (!identical(x[[i]], quote(expr = ))) walk(x[[i]])
    }
    for (e in parse(text = code)) walk(e)
    unique(out)
}, error = function(e) character(0))'''

# R's message for code it cannot parse, else ""
_PARSE_ERROR_R = '''function(code) tryCatch({ parse(text = code); "" },
    error = function(e) conditionMessage(e))'''

# TRUE for a name R finds as a non-function object (e.g. a constant such as
# pb(age, df = k), or the offsets site_transfer stores before its refit)
_IS_R_VALUE_R = '''function(v) exists(v, envir = globalenv()) &&
    !is.function(get(v, envir = globalenv()))'''

_r_check_functions = {}


def _r_check(name):
    """The R function of the column checks, defined on first use, so no R code
    runs when the package is imported."""
    if not _r_check_functions:
        _r_check_functions['formula_vars'] = robjects.r(_FORMULA_VARS_R)
        _r_check_functions['is_r_value'] = robjects.r(_IS_R_VALUE_R)
        _r_check_functions['parse_error'] = robjects.r(_PARSE_ERROR_R)
    return _r_check_functions[name]


def _names(names):
    """'a' or 'a', 'b' for an error message"""
    return ", ".join(repr(n) for n in names)


class _FitCheckOnly(Exception):
    """Raised by Gamlss.fit() in check-only mode once its checks have passed."""


@contextlib.contextmanager
def _fit_check_only():
    """Make Gamlss.fit() run its checks and stop before fitting (raising _FitCheckOnly)."""
    Gamlss._check_only = True
    Gamlss._check_passed = False
    try:
        yield
    finally:
        Gamlss._check_only = False


# =============================================================================
# PVC fixed-structure prediction patch
# =============================================================================
# Process-local, in-memory patch for a confirmed GAMLSS 5.4-22 bug in
# gamlss.pvc()'s prediction branch.
#
# Root cause (confirmed against the actual CRAN source of R/pvc.R):
# gamlss.pvc()'s factor-by prediction branch does:
#
#     longbeta <- as.vector(sapply(fit, function(l) l$beta))
#
# This assumes `fit` is always a per-level list -- the shape produced only
# by the default method="ML" fitting branch (fit[[i]] <- regpen(...) inside
# a loop over factor levels). But any fitting path that goes through
# regpenByFactor() -- a fixed lambda, a fixed df=, or method="GAIC"/"GCV" --
# returns ONE combined list (fit$beta, fit$edf, fit$fv) with a single
# stacked beta vector spanning every factor level. sapply() then iterates
# that combined list's own top-level elements (beta, edf, fv) instead of
# per-level sub-lists, and `l$beta` fails on the numeric vector/scalar it
# lands on with: "$ operator is invalid for atomic vectors"
#
# This patch splits that combined fit$beta into per-level blocks (in the
# actual levels(by.var) order, not a hardcoded one), with three fail-fast
# checks (factor level count, coefficient count, prediction-design
# dimension) before ever computing BX %*% longbeta, and falls back to the
# original, unmodified line whenever `fit` is already the correct per-level
# list (i.e. the default method="ML" path is left untouched).
#
# The same injected block also repairs a second, independent upstream bug
# in the same prediction branch: with exactly ONE new prediction row,
#     nx <- as.matrix(attr(x,"X"))[seq(length(y)+1,ll),]
# drops to a plain vector (R's default drop=TRUE on single-row subsetting),
# so FbyX(fac, nx) builds a p-by-nlev matrix instead of 1-by-(p*nlev) and
# BX %*% longbeta fails with "non-conformable arguments" -- for BOTH the
# per-level ML path and the combined-structure path. (pb() never hits this
# because its prediction is drop(nx %*% beta), and vector %*% vector is a
# valid inner product in R.) The fix restores nx to a 1-row matrix and
# recomputes BX before any beta handling, and is a no-op whenever two or
# more rows are being predicted.
#
# This does NOT modify the installed gamlss package files -- it only
# patches the in-memory R session for the current process, via
# assignInNamespace, and only for as long as that process is running.
#
# Independently validated end-to-end: 11/11 checks passed, covering the raw
# crash reproduction, patched-prediction finiteness, a real nonzero
# female/male gap (i.e. not collapsed to one shared curve), single-sex
# batch consistency with mixed-sex batches, reversed factor level order,
# the automatic ML branch being left bit-for-bit unaffected, the separate
# pb()-by= no-op finding, and the method="GAIC" case (which also goes
# through the combined-structure path, despite using no fixed df at all).
# Also confirmed end-to-end through Gamlss.fit()/.predict_all() directly
# (not just raw rpy2 calls).
# =============================================================================

_PVC_PATCH_R_CODE = r'''
install_pvc_fixed_structure_prediction_patch <- function() {
    orig_fn <- getFromNamespace("gamlss.pvc", "gamlss")
    fn_text <- deparse(orig_fn)

    target_line <- "longbeta <- as.vector(sapply(fit, function(l) l$beta))"
    hits <- grep(target_line, fn_text, fixed = TRUE)

    if (length(hits) != 1) {
        stop(paste0(
            "PVC fixed-structure prediction patch: expected exactly ONE ",
            "occurrence of the target line in gamlss.pvc(), found ", length(hits),
            ". This GAMLSS version's gamlss.pvc() source does not match what ",
            "this patch was written against -- refusing to patch blindly. ",
            "Installed GAMLSS version: ", as.character(packageVersion("gamlss")),
            ". Please review gamlss:::gamlss.pvc manually before proceeding."
        ))
    }

    replacement_lines <- c(
        'if (is.null(dim(nx))) {',
        '    nx <- matrix(nx, nrow = 1)',
        '    BX <- FbyX(fac, nx)',
        '}',
        'if (!is.null(fit$beta) && is.numeric(fit$beta)) {',
        '    combined.beta <- as.vector(fit$beta)',
        '    if (length(levels(by.var)) != nlev) {',
        '        stop("PVC fixed-structure prediction patch: factor level count mismatch (",',
        '             length(levels(by.var)), " vs expected ", nlev, ").")',
        '    }',
        '    if (length(combined.beta) != nlev * p) {',
        '        stop("PVC fixed-structure prediction patch: coefficient count mismatch (",',
        '             length(combined.beta), " vs expected ", nlev * p, ").")',
        '    }',
        '    factor.levels <- levels(by.var)',
        '    fit.for.prediction <- vector("list", nlev)',
        '    names(fit.for.prediction) <- factor.levels',
        '    for (.i in seq_len(nlev)) {',
        '        .first <- (.i - 1L) * p + 1L',
        '        .last  <- .i * p',
        '        fit.for.prediction[[.i]] <- list(beta = combined.beta[.first:.last])',
        '    }',
        '    longbeta <- unlist(lapply(fit.for.prediction, function(level.fit) as.vector(level.fit$beta)), use.names = FALSE)',
        '    if (length(longbeta) != ncol(BX)) {',
        '        stop("PVC fixed-structure prediction patch: design dimension mismatch (",',
        '             length(longbeta), " vs expected ", ncol(BX), ").")',
        '    }',
        '} else {',
        '    longbeta <- as.vector(sapply(fit, function(l) l$beta))',
        '}'
    )

    fn_text[hits] <- paste(replacement_lines, collapse = "\n")
    patched_fn <- eval(parse(text = paste(fn_text, collapse = "\n")))
    environment(patched_fn) <- environment(orig_fn)
    assignInNamespace("gamlss.pvc", patched_fn, ns = "gamlss")
    invisible(TRUE)
}
install_pvc_fixed_structure_prediction_patch()
'''


def _ensure_pvc_fixed_df_prediction_patch():
    """
    Install the patch described above, at most once per Python process.

    Safe to call before every predict_all() -- after the first successful
    call this is just a cheap attribute check, no R call at all. If the
    installed GAMLSS version's gamlss.pvc() source doesn't match what this
    patch was written against, this raises a RuntimeError (with the exact
    R-side message) rather than silently skipping or partially patching.
    """
    if getattr(_ensure_pvc_fixed_df_prediction_patch, "_installed", False):
        return
    try:
        robjects.r(_PVC_PATCH_R_CODE)
    except Exception as e:
        raise RuntimeError(
            "Failed to install the PVC fixed-structure prediction patch "
            "(needed for pvc(x, by=..., df=<fixed>) or "
            "pvc(x, by=..., control=pvc.control(method='GAIC'/'GCV')) terms). "
            f"Original error: {e}"
        ) from e
    _ensure_pvc_fixed_df_prediction_patch._installed = True


# Distribution functions (p/q/d<family>) on rows with a missing value: some
# gamlss.dist families stop with an error on any NA (SEP*, ST1/2, GT, SN*, GIG,
# the families that check mu/sigma > 0), others return NA. .normgamlss_safe()
# gives NA for those rows in every family; with no missing value it is the
# unchanged call, so complete data give the same numbers as before.
_SAFE_DIST_R_CODE = r'''
.normgamlss_safe <- function(f, x, ...) {
  pars <- list(...); lens <- vapply(pars, length, 1L); n <- max(length(x), lens)
  if (length(x) == 1L && n > 1L) x <- rep(x, n)   # qLG, qZIPF, qDEL, qGPO, qPIG(2) do not recycle x
  long <- lens == n; miss <- rep(FALSE, n)
  for (v in c(list(x), pars)) if (length(v) == n) miss <- miss | is.na(v) else if (anyNA(v)) miss[] <- TRUE
  if (!any(miss)) return(f(x, ...))
  out <- rep(NA_real_, n); ok <- !miss
  if (any(ok)) {
    args <- lapply(seq_along(pars), function(i) if (long[i]) pars[[i]][ok] else pars[[i]]); names(args) <- names(pars)
    out[ok] <- do.call(f, c(list(if (length(x) == n) x[ok] else x), args))
  }
  out
}
'''


def _ensure_safe_dist():
    """Define .normgamlss_safe() in R once per process."""
    if not getattr(_ensure_safe_dist, "_installed", False):
        robjects.r(_SAFE_DIST_R_CODE)
        _ensure_safe_dist._installed = True


# gamlss's predictAll() only knows the parameters a family keeps fixed (nu, tau of
# NET). A parameter fixed by the user (tau.fix = TRUE) has no formula, and
# predictAll() stops with "attempt to set an attribute on NULL". In that case the
# same per-parameter calls are made here, and the fixed parameter keeps its
# fitted constant. Every other model goes through predictAll() unchanged.
_PREDICT_ALL_R_CODE = r'''
.normgamlss_predict_all <- function(object, newdata, data, type) {
  fitted_by_family <- as.gamlss.family(object$family[1])$par
  user_fixed <- vapply(object$parameters, function(p)
    is.null(object[[paste0(p, ".terms")]]) && isTRUE(fitted_by_family[[p]]), TRUE)
  if (!any(user_fixed)) return(predictAll(object, newdata = newdata, data = data, type = type, se.fit = FALSE))
  out <- list()
  for (p in object$parameters)
    out[[p]] <- if (user_fixed[[p]] || !isTRUE(fitted_by_family[[p]])) rep(fitted(object, p)[1], nrow(newdata))
                else predict(object, newdata = newdata, data = data, what = p, type = type)
  out
}
'''


def _ensure_predict_all():
    """Define .normgamlss_predict_all() in R once per process."""
    if not getattr(_ensure_predict_all, "_installed", False):
        robjects.r(_PREDICT_ALL_R_CODE)
        _ensure_predict_all._installed = True


# create_site_adjusted_data(): moving a value to the reference site's distribution
# at the same centile, with the same p/q functions as z_score() and centiles()
# (their log.p and lower.tail arguments do not work in every gamlss.dist family)
_SITE_ADJUST_R_CODE = r'''
.normgamlss_site_map <- function(fam, y, own, delta, links) {
  fns <- paste0(c("p", "q"), fam); absent <- fns[!vapply(fns, exists, logical(1), mode = "function")]
  if (length(absent))
    stop(sprintf("create_site_adjusted_data: gamlss.dist has no %s for the %s family, so values cannot be moved to the reference site's distribution",
                 paste0(absent, "()", collapse = " or "), fam), call. = FALSE)
  ref <- own
  for (p in names(delta)) {
    lk <- gamlss.dist::make.link.gamlss(links[[p]])
    ref[[p]] <- lk$linkinv(lk$linkfun(own[[p]]) - delta[[p]])
  }
  discrete <- identical(tryCatch(get(fam)()$type, error = function(e) ""), "Discrete")
  pr <- do.call(.normgamlss_safe, c(list(get(paste0("p", fam)), y), own))
  if (discrete)   # counts: middle of the step at y, not its top
    pr <- pr - do.call(.normgamlss_safe, c(list(get(paste0("d", fam)), y), own)) / 2
  # a row is moved only if the model's own q() gives back its y: in a degenerate,
  # non-converged fit gamlss.dist returns Inf, 0 or an error there, and the row stays NA
  n <- length(y); qf <- get(paste0("q", fam)); pf <- get(paste0("p", fam)); out <- rep(NA_real_, n)
  rows <- function(pars, k) lapply(pars, function(v) if (length(v) == n) v[k] else v)
  q_at <- function(p, pars) tryCatch(do.call(.normgamlss_safe, c(list(qf, p), pars)), error = function(e)
    vapply(seq_along(p), function(i) tryCatch(do.call(qf, c(list(p[i]), lapply(pars, function(v) if (length(v) == length(p)) v[i] else v))),
                                              error = function(e) NA_real_), numeric(1)))
  if (discrete) {   # some count q() (qDBURR12) are not "smallest count with F >= p": step there with p()
    q_raw <- q_at
    q_at <- function(p, pars) {
      x <- q_raw(p, pars)
      F <- function(v) tryCatch(do.call(.normgamlss_safe, c(list(pf, v), pars)), error = function(e) rep(NA_real_, length(v)))
      for (it in 1:100) {
        up <- is.finite(x) & F(x) < p; up[is.na(up)] <- FALSE
        down <- is.finite(x) & !up & F(x - 1) >= p; down[is.na(down)] <- FALSE
        if (!any(up | down)) break
        if (it == 100) x[up | down] <- NA_real_ else { x[up] <- x[up] + 1; x[down] <- x[down] - 1 }
      }
      x
    }
  }
  k <- which(is.finite(pr) & pr >= 0 & pr <= 1)
  if (length(k)) {
    back <- q_at(pr[k], rows(own, k))
    k <- k[is.finite(back) & abs(back - y[k]) <= (if (discrete) 1e-8 else 1e-3 * (abs(y[k]) + 1))]
  }
  if (length(k)) out[k] <- q_at(pr[k], rows(ref, k))
  out[!is.finite(out)] <- NA_real_
  out
}

# TRUE if raising mu by d raises every quantile by d (location family) at these parameter values
.normgamlss_mu_shifts <- function(fam, pars) {
  d <- 0.01 * (abs(pars$mu) + 1); up <- pars; up$mu <- pars$mu + d
  ok <- tryCatch(all(vapply(c(0.05, 0.5, 0.95), function(p) { qf <- get(paste0("q", fam))
    a <- do.call(.normgamlss_safe, c(list(qf, p), pars)); b <- do.call(.normgamlss_safe, c(list(qf, p), up))
    all(is.finite(a) & is.finite(b)) && all(abs(b - a - d) <= 1e-6 * (abs(a) + 1)) }, logical(1))),
    error = function(e) FALSE)
  isTRUE(ok)
}
'''


def _ensure_site_adjust():
    """Define the create_site_adjusted_data() helpers in R once per process."""
    _ensure_safe_dist()
    if not getattr(_ensure_site_adjust, "_installed", False):
        robjects.r(_SITE_ADJUST_R_CODE)
        _ensure_site_adjust._installed = True


def _match_affected(affected, data):
    """
    affected as one value per row of data. A pandas Series is matched by its index: one
    with the same labels in another order is reordered; one with other labels (e.g. made
    with pd.Series(values) for a filtered table) raises a clear error (before, the labels
    that did not match became missing statuses and the error blamed the data).
    """
    if isinstance(affected, pd.Series) and len(affected) == len(data) and not affected.index.equals(data.index):
        if affected.index.is_unique and set(affected.index) == set(data.index):
            return affected.reindex(data.index)
        raise ValueError("affected is a pandas Series whose index does not match the data's index. "
                         "Pass affected.values to match the rows by position, or a Series with the "
                         "data's index.")
    return affected


def _check_centiles(centiles):
    """Centiles are percentages strictly between 0 and 100. 0 and 100 gave -inf/inf, and
    fractions (0.03 for the 3rd centile) gave extreme centiles, both without a warning."""
    c = np.atleast_1d(np.asarray(centiles, dtype=float))
    if c.size == 0 or not np.all(np.isfinite(c)) or np.any(c <= 0) or np.any(c >= 100):
        raise ValueError(f"centiles must be percentages between 0 and 100 (not 0 or 100 themselves), "
                         f"e.g. [3, 50, 97]; got {list(np.atleast_1d(centiles))}")
    if np.all(c < 1):
        warnings.warn(f"All centiles are below 1 ({list(c)}). They are percentages: the 3rd centile is 3, "
                      f"not 0.03.", UserWarning, stacklevel=3)


def _warn_missing_rows(predictions, values, what):
    """One warning when rows have no prediction (unseen level, missing input) or no value."""
    miss = predictions.isna().any(axis=1).values
    if values is not None:
        miss = miss | pd.isna(np.asarray(values, dtype=float))
    if miss.any():
        warnings.warn(f"{int(miss.sum())} row(s) have no prediction (e.g. unseen site, missing input) "
                      f"or no observed value; their {what} are NaN.", UserWarning, stacklevel=3)


# Status strings that mean "healthy control". The WHOLE label must be one of
# these (ignoring case, surrounding spaces and '_'), so 'Healthy', 'HEALTHY' and
# 'healthy_control' match, while 'unhealthy', 'non-healthy' or 'not healthy' do
# not (a substring test let all of those through).
HEALTHY_LABELS = ('healthy', 'healthy control', 'healthy controls', 'control', 'controls')


def _is_healthy_label(value):
    """True if a status value is a string in HEALTHY_LABELS (whole label, any case)."""
    if not isinstance(value, str):
        return False
    return ' '.join(value.replace('_', ' ').lower().split()) in HEALTHY_LABELS


def _check_unclear_healthy_labels(values):
    """
    Raise a ValueError if any status label mentions 'healthy' or 'control' but
    is not in HEALTHY_LABELS (e.g. 'healthy subject', 'HealthyControl',
    'unhealthy'). Such rows would otherwise be left out of the healthy group
    without notice, so the user has to rename them first.
    """
    unclear = {}
    for v in values:
        if isinstance(v, str) and not _is_healthy_label(v):
            words = ' '.join(v.replace('_', ' ').lower().split())
            if 'healthy' in words or 'control' in words:
                unclear[v] = unclear.get(v, 0) + 1
    if unclear:
        found = ', '.join(f"'{k}' ({n} row{'s' if n != 1 else ''})" for k, n in unclear.items())
        raise ValueError(
            f"Unclear affected-status label(s): {found}. They mention 'healthy' or "
            f"'control' but are not an accepted healthy label, so it is not clear "
            f"whether these subjects are healthy. Rename them before calling: "
            f"healthy subjects to 'None' or one of {list(HEALTHY_LABELS)} (any case; "
            f"'_' counts as a space), and affected subjects to a condition name that "
            f"does not contain 'healthy' or 'control' (e.g. 'MDD', 'patient')."
        )


def _check_missing_status(values, treat_missing_as_healthy=False):
    """
    Raise a ValueError if any status value is missing (NaN or None), unless
    treat_missing_as_healthy is True. A missing diagnosis is not a healthy one:
    counting these subjects as healthy can put patients in the evaluation
    sample without notice. The string 'None' is not missing.
    """
    n_missing = int(pd.isna(pd.Series(values, dtype=object)).sum())
    if n_missing and not treat_missing_as_healthy:
        raise ValueError(
            f"{n_missing} of {len(values)} subjects have a missing affected status "
            f"(NaN or None). A missing diagnosis is not a healthy one, so these "
            f"subjects are not counted as healthy. Give each subject a status: "
            f"healthy subjects 'None' or one of {list(HEALTHY_LABELS)}, the others a "
            f"condition name, or drop the unlabelled rows. If missing really means "
            f"healthy in your data, pass treat_missing_as_healthy=True. Note that "
            f"pd.read_csv reads the text None as missing; read the file with "
            f"keep_default_na=False, na_values=[''] to keep it."
        )


def _controls_as_none(affected):
    """
    For the plotting methods only: map every label that means "healthy
    control" to the string 'None', the label the plots draw as Controls.

    Controls are NaN/None, the string 'None', and the labels in HEALTHY_LABELS
    (e.g. 'healthy', 'Healthy Control') - the same string rule
    _filter_healthy_subjects uses.
    Every other label is kept as its own group. Labels that mention 'healthy'
    or 'control' but are not in HEALTHY_LABELS raise a ValueError. Returns the
    same kind of container it was given (a Series keeps its index).
    """
    _check_unclear_healthy_labels(np.asarray(affected, dtype=object).ravel())
    def is_control(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return True
        return str(v).lower().strip() == 'none' or _is_healthy_label(v)

    if isinstance(affected, pd.Series):
        return affected.astype(object).map(lambda v: 'None' if is_control(v) else v)
    arr = np.asarray(affected, dtype=object)
    return np.array(['None' if is_control(v) else v for v in arr], dtype=object)


FUNC_NAME_NOT_NEEDED = ("func_name is no longer needed: the model's own family is always used. "
                        "Leave it out; it will be removed in the next version.")


def _warn_func_name_passed(func_name, level):
    """
    FutureWarning when the user passes func_name. `level` is how many frames above
    this function the user's call is (2 for a public function calling this directly).
    The package passes func_name between its own functions, so a call from inside
    normgamlss stays silent and each user call warns once.
    """
    if func_name is None:
        return
    caller = sys._getframe(level).f_globals.get('__name__', '')
    if caller == 'normgamlss' or caller.startswith('normgamlss.'):
        return
    warnings.warn(FUNC_NAME_NOT_NEEDED, FutureWarning, stacklevel=level + 1)


class Gamlss:
    # instances that have claimed an R object, so __del__ can tell whether
    # another live instance still uses the same R name
    _live_instances = weakref.WeakSet()
    # set by _fit_check_only(): fit() runs its checks only
    _check_only = False
    # set by fit() in check-only mode once its checks have passed
    _check_passed = False

    def __init__(self, model_name, x_vals, y_val):
        """
        Initialize a GAMLSS model wrapper (no R model is fit yet -- call
        fit() next).

        Parameters:
        - model_name (str): Name for the R model object.
        - x_vals (list of str): Predictor variable names.
        - y_val (str): Name of the target variable.
        """
        self.model_name = model_name
        self.x_vals = x_vals
        self.y_val = y_val


    def _claim_ownership(self):
        """
        Tag the R object currently bound to self.model_name as owned by
        this Python instance, using a unique ID stored as an R attribute.

        __del__ checks this tag before deleting anything, so it only ever
        removes the R object this instance actually created/loaded --
        never a different model that has since been fit or loaded under
        the same name by another Gamlss instance. Called at the end of
        fit() and load_model(), i.e. whenever a new R object is bound to
        self.model_name.
        """
        self._owner_id = uuid.uuid4().hex
        robjects.r(f'attr({self.model_name}, "py_owner_id") <- "{self._owner_id}"')
        Gamlss._live_instances.add(self)

    def __del__(self):
        """
        Destructor. Removes the R object bound to self.model_name ONLY if
        it still carries this instance's ownership tag (set by
        _claim_ownership() in fit()/load_model()).

        This makes cleanup safe under Python's actual object-lifetime
        rules: __del__ can fire for reasons other than an explicit
        `del model` -- e.g. reassigning the variable, a temporary object
        going out of scope, or Python's cyclic garbage collector running
        at an unpredictable later point. Without the ownership check, any
        of those could delete a *different*, currently-in-use R model that
        happens to share the same model_name (e.g. after re-fitting under
        that name in a later cell). With it: `del model` (or the object
        simply falling out of scope) still cleans up the model this
        instance owns, but can never delete one it doesn't.
        """
        try:
            if hasattr(self, 'model_name') and self.model_name and hasattr(self, '_owner_id'):
                if robjects.r(f"exists('{self.model_name}')")[0]:
                    current_owner = robjects.r(f'attr({self.model_name}, "py_owner_id")')
                    # attr() returns R NULL (length 0) if the object was never
                    # tagged, or a length-1 character vector if it was.
                    if len(current_owner) > 0 and str(current_owner[0]) == self._owner_id:
                        # Another live instance still uses this name (e.g. a copy
                        # loaded from the same file, or the model a loaded copy
                        # replaced): hand the object to it instead of removing it,
                        # so that instance keeps working and removes it later.
                        heir = next((o for o in list(Gamlss._live_instances)
                                     if o is not self and getattr(o, 'model_name', None) == self.model_name
                                     and hasattr(o, '_owner_id')), None)
                        if heir is not None:
                            robjects.r(f'attr({self.model_name}, "py_owner_id") <- "{heir._owner_id}"')
                        else:
                            robjects.r(f"rm({self.model_name})")

                # Multiple garbage collections (only an instance that fitted or
                # loaded a model has R memory to free)
                robjects.r("gc()")
                robjects.r("gc()")

                gc.collect()

        except:
            pass  

    def _check_columns(self, r_code, data):
        """
        Raise a ValueError, before anything is fitted, when x_vals or y_val
        name a column the data does not have, or when the formulas in r_code
        use a variable that is a column of the data but not in x_vals, or that
        is neither a column nor an R object (R would stop on it anyway).
        """
        missing = [c for c in list(self.x_vals) + [self.y_val] if c not in data.columns]
        if missing:
            raise ValueError(f"{_names(missing)} (from x_vals / y_val) "
                             f"{'is not a column' if len(missing) == 1 else 'are not columns'} of the data.")
        used = [str(v) for v in _r_check('formula_vars')(r_code) if str(v) != self.y_val and str(v) != '.']
        not_listed = [v for v in used if v in data.columns and v not in self.x_vals]
        if not_listed:
            one = len(not_listed) == 1
            raise ValueError(f"The formula uses {_names(not_listed)}, which {'is' if one else 'are'} not in x_vals. "
                             f"Add {'it' if one else 'them'} to x_vals: predict_all(), z_score() and centiles() "
                             f"pass only the x_vals columns to R.")
        unknown = [v for v in used if v not in data.columns and not _r_check('is_r_value')(v)[0]]
        if unknown:
            raise ValueError(f"The formula uses {_names(unknown)}, which "
                             f"{'is not a column' if len(unknown) == 1 else 'are not columns'} of the data.")

    def _func_name(self, func_name):
        """
        The distribution name for the p/q/d functions: the model's own family when
        func_name is None. A func_name that differs from the model's family raises
        (it used to give wrong z-scores and centiles without any warning), unless it
        names another version of the same family (ST3C is stored as 'ST3').
        Passing func_name shows a FutureWarning: it is no longer needed.
        """
        _warn_func_name_passed(func_name, 3)   # this <- public method <- the user's call
        family = str(robjects.r(f'{self.model_name}$family[1]')[0])
        if func_name is None:
            return family
        if func_name != family and re.fullmatch(r'[A-Za-z.][A-Za-z0-9._]*', str(func_name)):
            same_family = robjects.r(f'''local({{
                f <- get0("{func_name}", mode = "function")
                o <- NULL
                if (!is.null(f)) invisible(capture.output(o <- tryCatch(suppressMessages(f()), error = function(e) NULL)))
                inherits(o, "gamlss.family") && identical(o$family[1], "{family}")
            }})''')[0]
            if same_family:
                return func_name
        if func_name != family:
            raise ValueError(f"func_name='{func_name}' does not match the model's family '{family}'. "
                             f"Leave func_name out to use the model's own family.")
        return func_name

    def fit(self, r_code, data):
        """
        Fit a GAMLSS model using the provided R code.

        Before anything is sent to R, r_code is scanned (as plain text) for
        two known GAMLSS smoother pitfalls and a UserWarning is raised for
        each one found -- this never blocks fitting, since a pvc(by=, df=)
        model can still be fit and later predicted successfully once the
        compatibility patch is applied:
        - pb(x, by=...): pb() has no `by` parameter and silently ignores it
          (fits one shared curve, not one per group). Use pvc(x, by=...).
        - pvc(x, by=..., df=<fixed>): known GAMLSS 5.4-22 predict_all() crash,
          handled automatically by the compatibility patch (see the
          "PVC fixed-structure prediction patch" section in this file).

        Parameters:
        - r_code (str): R code as a string, defining the model formula and other arguments.
        - data (pandas.DataFrame): DataFrame containing the data for fitting the model.

        Returns:
        - None
        """
        # Replace 'model' with self.model_name and 'y' with self.y_val, as whole R names (a dot
        # belongs to an R name: the y in y.thick is not replaced) and in one pass (a model
        # named 'y' or 'fit.y' is not replaced again)
        names = {'model': self.model_name, 'y': self.y_val}
        r_code_formatted = re.sub(r'(?<![\w.])(model|y)(?![\w.])', lambda m: names[m.group(1)], r_code)

        # code R cannot parse stops here with R's own message (line and position),
        # before any data is sent to R
        parse_error = str(_r_check('parse_error')(r_code)[0])
        if parse_error:
            raise ValueError(f"R cannot parse the model code: {parse_error}")

        self._check_columns(r_code_formatted, data)
        if Gamlss._check_only:
            Gamlss._check_passed = True
            raise _FitCheckOnly()

        for message in check_formula_compatibility(r_code):
            warnings.warn(message, UserWarning, stacklevel=2)

        global_data_name = f"{self.model_name}_traindata"
        try:
            with localconverter(robjects.default_converter + pandas2ri.converter):
                r_data = robjects.conversion.py2rpy(data)
                robjects.globalenv[global_data_name] = r_data

                # Insert the data parameter into every gamlss() call (the whole code is kept;
                # make.link.gamlss( and the like are other functions and left alone)
                r_code_final, n_calls = re.subn(r'(?<![\w.])gamlss\(', f"gamlss(data = {global_data_name}, ",
                                                r_code_formatted)
                if n_calls == 0:
                    raise ValueError("Invalid R code: 'gamlss(' not found in the provided code.")

                robjects.r(r_code_final)
        finally:
            # the copy of the data is removed also when the fit fails
            robjects.r(f'if (exists("{global_data_name}")) rm({global_data_name})')
        self._claim_ownership()

    def predict_all(self, test_data, train_data, transform=True, verbose=False):
        """
        Predict from the fitted GAMLSS model.

        Before any R prediction runs, this installs (once per process) a
        validated compatibility patch for a confirmed GAMLSS 5.4-22 bug:
        pvc(x, by=<factor>, df=<fixed>) -- or by= combined with
        control=pvc.control(method='GAIC'/'GCV') -- raises "$ operator is
        invalid for atomic vectors" when predicting on new data, because
        gamlss.pvc()'s prediction branch assumes a per-level list structure
        that only the default method='ML' fitting branch actually produces.
        See the "PVC fixed-structure prediction patch" section above in this file for
        the full diagnosis and independent validation (11/11 checks passed).
        Models that don't use pvc() are unaffected -- the patch only changes
        behavior when gamlss.pvc()'s prediction branch is actually invoked.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - transform (bool): Whether to apply transformations. Default is True.
        - verbose (bool): Whether to print the model summary, link functions and transformations applied. Default is False.

        Returns:
        - numpy.ndarray: Predicted values for the available parameters (mu, sigma, nu, and tau).
        """
        import io
        from contextlib import redirect_stdout, redirect_stderr
        from normgamlss import direct_predict as _direct
        if train_data is None or _direct.is_slim(self.model_name):
            return _direct.slim_predict_all(self, test_data, transform=transform, verbose=verbose)

        # gamlss's predictAll() stops on an empty table and on any row with a
        # missing predictor: predict the complete rows, give the others NaN
        # (complete data take the unchanged path below)
        x_cols = [c for c in self.x_vals if c in test_data.columns]
        missing = test_data.loc[:, x_cols].isna()
        if len(test_data) == 0 or missing.values.any():
            rows_missing = missing.any(axis=1).values
            params = [f"{p}_pred" for p in robjects.r(f"{self.model_name}$parameters")]
            out = pd.DataFrame(np.nan, index=[str(i + 1) for i in range(len(test_data))], columns=params)
            if rows_missing.any():
                counts = ", ".join(f"{c}: {int(n)}" for c, n in missing.sum().items() if n)
                warnings.warn(f"{int(rows_missing.sum())} row(s) have missing values ({counts}); "
                              f"their predictions are NaN", UserWarning, stacklevel=2)
            if (~rows_missing).any():
                part = self.predict_all(test_data.loc[~rows_missing], train_data, transform=transform, verbose=verbose)
                out.iloc[np.where(~rows_missing)[0]] = part.values
            return out
        _ensure_pvc_fixed_df_prediction_patch()
        
        # Response apply the transformation internally and link does not
        type_val = "response" if transform else "link"
        train_data_name = f"{self.model_name}_traindata"
        test_data_name = f"{self.model_name}_newdata"

        x_vals = self.x_vals
        y_val = self.y_val
        columns = x_vals + [y_val]

        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data.loc[:,columns])
            r_test_data = robjects.conversion.py2rpy(test_data.loc[:,x_vals])
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data

            # # Update model's data reference
            # robjects.r(f"""
            #     {self.model_name}$data <- {train_data_name}
            #     {self.model_name}$call$data <- as.name("{train_data_name}")
            # """)

            # Suppress R output
            captured_output = io.StringIO()
            with redirect_stdout(captured_output), redirect_stderr(captured_output):
                # Get the available parameters from the fitted model
                available_params = robjects.r(f"{self.model_name}$parameters")
                param_names = list(available_params)
                link_funcs = []

                _ensure_predict_all()
                r_code = f"""
                    m_predicted <- .normgamlss_predict_all({self.model_name},
                                            newdata = {test_data_name},
                                            data = {train_data_name},
                                            type = "{type_val}")
                """

                for param in param_names:
                    # a parameter the family keeps fixed (e.g. nu, tau of NET) has no link
                    link_func = robjects.r(f'if (is.null({self.model_name}${param}.link)) "fixed" '
                                           f'else {self.model_name}${param}.link')[0]
                    link_funcs.append(link_func)
                    r_code += f"""
                        {param}_pred <- m_predicted${param}
                    """

                r_code += f"""
                    data.frame({', '.join(f'{param}_pred' for param in param_names)})
                """
                
                predictions = robjects.r(r_code)

            # Print verbose information if requested
            if verbose:
                print("Model summary:")
                summary = robjects.r(f"capture.output(summary({self.model_name}))")
                for line in summary:
                    print(line)
                
                print("\nLink functions:")
                for param, link_func in zip(param_names, link_funcs):
                    print(f"{param}_link: {link_func}")

                print("\nTransformations applied:" if transform else "\nNo transformations applied.")

            # Remove the assigned variables
            robjects.r(f'rm({train_data_name})')
            robjects.r(f'rm({test_data_name})')

            return predictions
 
            
    def z_score(self, test_data, train_data, func_name=None):
        """
        Calculate Z-scores for the test data.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.

        Returns:
        - numpy.ndarray: Z-scores for the test data.
        """

        func_name = 'p' + self._func_name(func_name)
        # z-scores need the observed values (before: an R error 'Non-numeric argument')
        if self.y_val not in test_data.columns:
            raise ValueError(f"The column '{self.y_val}' is not present in the test data: z-scores need the observed values.")
        predictions = self.predict_all(test_data, train_data, transform=True)
        param_names = predictions.columns
        
        train_data_name = f"{self.model_name}_traindata"
        test_data_name = f"{self.model_name}_newdata"

        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data)
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data

            for param in param_names:
                param_pred = predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

            _ensure_safe_dist()
            _warn_missing_rows(predictions, test_data[self.y_val].values if self.y_val in test_data.columns else None,
                               "z-scores")
            r_code = f"""
            m_quantiles <- .normgamlss_safe({func_name}, {test_data_name}${self.y_val}, {param_inputs})

            # Bound the quantiles to avoid infinite z-scores
            # Use bounds slightly inside [0,1] to avoid qnorm(0) = -Inf and qnorm(1) = +Inf

            m_quantiles_bounded <- pmax(pmin(m_quantiles, 0.999999), 0.000001)

            z_scores <- qnorm(m_quantiles_bounded, mean = 0, sd = 1)
            z_scores
            """

            # Capture and suppress the R output
            z_scores = robjects.r(r_code)

        # Remove the assigned variables
        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        for param in param_names:
            robjects.r(f'rm({param})')

        return np.array(z_scores)

            
    def plot_z_scores(self, test_data, train_data, affected=None, func_name=None, 
                    x_var='age', x_var_name='Age', figsize=None, 
                    save_image=None, file_name=None, dpi=300,
                    font_size=[15, 13, 13, 11], title=None,
                    use_transfer=False, gam_refit_path=None,
                    plot_scatter=True, show_calibration_band=False,
                    panels='both',
                    point_color=None, save_pdf=False, ax=None,
                    params_to_adjust=None, adjustment_covariates=None):
        """
        Plot z-scores with reference lines at +/-1.96 and 0. By default,
        produces two independent figures: z-scores against x_var, and
        each group's z-score distribution with the percentage exceeding
        +/-1.96 annotated per group -- each sized normally for its own
        content, displayed one after another. See `panels` to show only
        one of the two.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - affected (numpy.ndarray, optional): Array of labels indicating affected status.
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - x_var (str): Name of the column to use for the x-axis (default is 'age')
        - x_var_name (str): Label for the x-axis (default is 'Age')
        - figsize (tuple, optional): Figure size as (width, height). If
            None (default), sized automatically based on `panels` and,
            for the distribution panel, how many groups are present.
        - save_image (str, optional): Folder path to save the image (default is None)
        - file_name (str, optional): File name for the saved image (default is None)
        - dpi (int): DPI for the saved image (default is 300)
        - font_size (list): Font sizes for [title, x-axis, y-axis, legend] (default is [15, 13, 13, 11])
        - title (str, optional): Custom title for the plot (default is None).
            Applies to the vs.-x_var panel, or to the distribution panel
            if panels='distribution'.
        - use_transfer (bool): If True, use site transfer adjustments for z-score calculation (default is False)
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required if use_transfer=True.
        - plot_scatter (bool): If True, draw the individual z-score points
            in the vs.-x_var panel (default is True). Doesn't affect the
            distribution panel, which always shows individual points.
        - show_calibration_band (bool): If True, overlay a smoothed mean +/- SD
            calibration trend across x_var on the vs.-x_var panel (default
            is False). Silently skipped if x_var isn't numeric or there
            isn't enough data to bin meaningfully.
        - panels ({'both', 'scatter', 'distribution'}): Which panel(s) to
            draw (default is 'both'):
            - 'scatter': only the z-scores vs. x_var panel (the previous
              default appearance).
            - 'distribution': only the per-group distribution panel.
            - 'both': both, as two independent figures (unless you pass
              your own ax=, see below).
        - point_color (str, optional): Hex color for the scatter points,
            calibration band, and the reference/Controls group in the
            distribution panel. Defaults to a colorblind-safe blue.
        - save_pdf (bool): If True, additionally save a vector .pdf copy
            alongside the primary saved image (default is False).
        - ax (matplotlib.axes.Axes or (Axes, Axes), optional): Existing
            Axes to draw into, for composing this plot into your own
            figure/subplot grid. Pass a single Axes when panels is
            'scatter' or 'distribution'; pass a 2-tuple/list of two Axes
            (scatter_ax, distribution_ax) when panels is 'both', e.g.
            fig, axes = plt.subplots(2, 1); model.plot_z_scores(..., ax=axes).
            If provided, this function draws into it instead of creating
            its own figure(s), and skips plt.show()/save_image (you
            control display and saving). If None (default), panels='both'
            creates two independent, normally-sized figures (not one
            combined subplot grid) -- each keeps its own natural size
            exactly as it would alone, and they're simply displayed one
            after another.
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - adjustment_covariates (list of str or None, optional): Covariate columns the
            transfer was fitted with (site_transfer's adjustment_covariates). Only
            used if use_transfer=True; required when the adjustment model has
            covariate terms (an error is raised otherwise).

        Returns:
        - (fig, ax): the matplotlib Figure(s) and Axes used. When panels
          is 'scatter' or 'distribution': a single (Figure, Axes) pair,
          unchanged from before. When panels is 'both' and ax=None: a
          ((scatter_fig, distribution_fig), (scatter_ax, distribution_ax))
          pair -- two independent figures. When panels='both' and ax= was
          provided: (fig, (scatter_ax, distribution_ax)), since both
          Axes already share the one figure you built.
        """
        func_name = self._func_name(func_name)
        import os
        from normgamlss.plot_style import (
            apply_publication_style, qualitative_styles, save_figure,
            draw_zscore_calibration_band, draw_zscore_group_violins, BLUE, GREY,
        )
        apply_publication_style()

        if panels not in ('both', 'scatter', 'distribution'):
            raise ValueError("panels must be one of 'both', 'scatter', 'distribution'")

        if use_transfer and gam_refit_path is None:
            raise ValueError("gam_refit_path must be provided when use_transfer=True")
        
        if use_transfer and not os.path.exists(gam_refit_path):
            raise FileNotFoundError(f"Transfer model not found: {gam_refit_path}")

        if use_transfer:
            from normgamlss.site_transfer_utils import z_score_transfer
            z_scores = z_score_transfer(
                self, gam_refit_path, test_data, train_data, func_name,
                params_to_adjust=params_to_adjust,
                adjustment_covariates=adjustment_covariates
            )
        else:
            z_scores = self.z_score(test_data, train_data, func_name=func_name)

        x_values = test_data.loc[:, x_var].values
        point_color = point_color or BLUE

        # Group membership is computed once, up front, and shared by both
        # panels -- so the scatter panel's colors and the distribution
        # panel's violins always agree on who belongs to which group.
        if affected is not None:
            affected = _controls_as_none(affected)   # 'healthy' labels -> Controls
            affected_arr = pd.Series(np.asarray(affected))
            unaffected_mask = (affected_arr.isna() | (affected_arr == 'None')).to_numpy()
            base_label = 'Controls'
            unique_labels = pd.Series(affected).dropna().unique()
            unique_labels = [lbl for lbl in unique_labels if lbl != 'None']
            group_styles = qualitative_styles(len(unique_labels), exclude=point_color)
        else:
            unaffected_mask = np.ones(len(x_values), dtype=bool)
            base_label = 'Observed data'
            unique_labels = []
            group_styles = []

        groups = {base_label: (z_scores[unaffected_mask], point_color)}
        for label, (color, marker) in zip(unique_labels, group_styles):
            label_indices = np.where(affected == label)[0]
            groups[label] = (z_scores[label_indices], color)

        # Shared y-axis range for both panels -- computed once from the
        # full set of z-scores, so the scatter panel and the distribution
        # panel always show the same vertical scale (not a linked/shared
        # matplotlib axis, just the same numeric range), making them
        # directly visually comparable even as two separate figures.
        finite_z = np.asarray(z_scores, dtype=float)
        finite_z = finite_z[~np.isnan(finite_z)]
        if len(finite_z):
            y_max = min(max(np.max(np.abs(finite_z)), 1.96) * 1.1 + 0.35, 6.2)
        else:
            y_max = 1.96 * 1.1 + 0.35

        # ---- figure / axes setup ----
        # panels='both' with no ax= given creates two INDEPENDENT figures
        # -- the scatter panel at its normal standalone size (exactly like
        # panels='scatter' alone), and the distribution panel sized for
        # its own content -- rather than forcing both into one shared
        # subplot grid, which would distort either panel's natural
        # proportions to fit the other. Passing your own ax=(ax1, ax2)
        # still lets you combine them into one figure if you want that.
        externally_provided_ax = ax is not None
        default_scatter_figsize = figsize if figsize is not None else (8, 5)
        if figsize is not None:
            default_dist_figsize = figsize
        else:
            dist_width = max(4.0, 1.1 + 1.15 * len(groups))
            default_dist_figsize = (dist_width, 5)

        if panels == 'both':
            if externally_provided_ax:
                if not (hasattr(ax, '__len__') and len(ax) == 2):
                    raise ValueError(
                        "When panels='both', ax= must be a 2-tuple/list of "
                        "two Axes, e.g. ax=(ax_top, ax_bottom)."
                    )
                ax_scatter, ax_dist = ax
                fig_scatter = ax_scatter.figure
                fig_dist = ax_dist.figure
            else:
                fig_scatter, ax_scatter = plt.subplots(figsize=default_scatter_figsize)
                fig_dist, ax_dist = plt.subplots(figsize=default_dist_figsize)
        elif panels == 'scatter':
            if externally_provided_ax:
                ax_scatter = ax
                fig_scatter = ax_scatter.figure
            else:
                fig_scatter, ax_scatter = plt.subplots(figsize=default_scatter_figsize)
            ax_dist = None
            fig_dist = None
        else:  # 'distribution'
            if externally_provided_ax:
                ax_dist = ax
                fig_dist = ax_dist.figure
            else:
                fig_dist, ax_dist = plt.subplots(figsize=default_dist_figsize)
            ax_scatter = None
            fig_scatter = None

        # ---- scatter panel: z-scores vs. x_var ----
        if ax_scatter is not None:
            if show_calibration_band:
                draw_zscore_calibration_band(ax_scatter, x_values, z_scores, color=point_color)

            if plot_scatter:
                ax_scatter.scatter(x_values[unaffected_mask], z_scores[unaffected_mask], s=16,
                                   alpha=0.55, color=point_color, linewidths=0, zorder=3,
                                   label=base_label)
                for label, (color, marker) in zip(unique_labels, group_styles):
                    label_indices = np.where(affected == label)[0]
                    ax_scatter.scatter(x_values[label_indices], z_scores[label_indices],
                                       color=color, marker=marker, s=16, alpha=0.6,
                                       linewidths=0, zorder=4, label=label)

            # Reference lines: +/-1.96 (95% band) and 0
            ax_scatter.axhline(-1.96, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1)
            ax_scatter.axhline(1.96, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1,
                               label='±1.96 SD')
            ax_scatter.axhline(0, color=GREY, linestyle='-', linewidth=0.8, alpha=0.6, zorder=1)
            ax_scatter.set_ylim(-y_max, y_max)

            title_text = title if title is not None else f'Z-scores vs. {x_var_name}'
            if use_transfer:
                title_text += ' (Transfer Adjusted)'
            ax_scatter.set_title(title_text, fontsize=font_size[0])
            ax_scatter.set_xlabel(x_var_name, fontsize=font_size[1])
            ax_scatter.set_ylabel('Z-score', fontsize=font_size[2])
            # Exact same external placement as every other single-panel
            # plot in this package -- unaffected by panels='both', since
            # this is now always its own independent figure.
            ax_scatter.legend(loc='upper left', bbox_to_anchor=(1.02, 1),
                              fontsize=font_size[3], frameon=False)
            fig_scatter.tight_layout()

        # ---- distribution panel: per-group z-score distribution ----
        if ax_dist is not None:
            draw_zscore_group_violins(ax_dist, groups, threshold=1.96, y_max=y_max)
            dist_title = 'Distribution by Group' if affected is not None else 'Distribution'
            if ax_scatter is None and title is not None:
                dist_title = title
            ax_dist.set_ylabel('Z-score', fontsize=font_size[2])
            ax_dist.set_title(dist_title, fontsize=font_size[0])
            ax_dist.tick_params(axis='x', labelsize=font_size[2])
            # What the per-group "%" figures mean -- kept out of the plot
            # area itself, as a small caption under the panel.
            ax_dist.annotate('% of each group with |Z| > 1.96',
                             xy=(0.5, -0.14), xycoords='axes fraction',
                             ha='center', va='top', fontsize=9, color=GREY)
            fig_dist.tight_layout()

        # Save each figure we own (only when we created it -- if the
        # caller passed ax=, they own display/saving of their own figure)
        if save_image is not None and not externally_provided_ax:
            extra_formats = ['pdf'] if save_pdf else None
            two_files = fig_scatter is not None and fig_dist is not None
            if fig_scatter is not None:
                fname = file_name or f'z_scores_vs_{x_var}_{func_name}.png'
                if two_files and file_name is not None:
                    base, ext = os.path.splitext(file_name)
                    fname = f'{base}_scatter{ext or ".png"}'
                for p in save_figure(fig_scatter, save_image, fname, dpi=dpi,
                                     extra_formats=extra_formats):
                    print(f"Figure saved to {p}")
            if fig_dist is not None:
                if two_files and file_name is not None:
                    base, ext = os.path.splitext(file_name)
                    fname = f'{base}_distribution{ext or ".png"}'
                elif file_name is not None:
                    fname = file_name
                else:
                    fname = f'z_scores_distribution_{func_name}.png'
                for p in save_figure(fig_dist, save_image, fname, dpi=dpi,
                                     extra_formats=extra_formats):
                    print(f"Figure saved to {p}")

        if not externally_provided_ax:
            plt.show()

        if panels == 'both':
            if externally_provided_ax:
                return fig_scatter, (ax_scatter, ax_dist)
            return (fig_scatter, fig_dist), (ax_scatter, ax_dist)
        elif panels == 'scatter':
            return fig_scatter, ax_scatter
        else:
            return fig_dist, ax_dist


    def _filter_healthy_subjects(self, data, affected=None, affected_col_name='affected',
                                 treat_missing_as_healthy=False):
        """
        Filter data to include only healthy subjects based on various affected status formats.
        
        Supports:
        - The string 'None' (considered healthy)
        - Missing values (NaN or None): raise a ValueError, or count as healthy
          when treat_missing_as_healthy=True
        - Binary masking: 0 (healthy), 1 (affected)  
        - Healthy labels: the whole string is one of HEALTHY_LABELS, any case
          ('healthy', 'healthy control(s)', 'control(s)'). Other labels that
          mention 'healthy' or 'control' (e.g. 'healthy subject', 'unhealthy')
          raise a ValueError asking to rename them
        
        Parameters:
        - data (pandas.DataFrame): The data to filter
        - affected (array-like, optional): Array indicating affected status. If None, tries to find column in data.
        - affected_col_name (str): Name of the column to look for if affected is None (default is 'affected')
        - treat_missing_as_healthy (bool): Count subjects with a missing status (NaN or None)
          as healthy. Default False, which raises a ValueError instead
        
        Returns:
        - pandas.DataFrame: Filtered data containing only healthy subjects
        """
        # If no affected array provided, try to find it in the dataframe
        if affected is None:
            if affected_col_name in data.columns:
                print(f"No 'affected' array provided. Using '{affected_col_name}' column from data.")
                affected = data[affected_col_name].values
            else:
                print(f"Warning: No 'affected' array provided and no '{affected_col_name}' column found in data.")
                print("Assuming all subjects are healthy.")
                return data.copy()
        
        if len(affected) != len(data):
            raise ValueError(f"Length mismatch: 'affected' array length ({len(affected)}) must match data length ({len(data)})")
        affected = _match_affected(affected, data)
        
        # Convert to pandas Series for easier handling
        affected_series = pd.Series(affected, index=data.index)
        
        # Initialize healthy mask as all False
        healthy_mask = pd.Series(False, index=data.index)
        
        # Case 1: 'None' is healthy; missing values (NaN or None) only when
        # treat_missing_as_healthy=True, otherwise they raise
        _check_missing_status(affected_series, treat_missing_as_healthy)
        none_mask = affected_series.isna() | (affected_series == 'None')
        
        # Case 2: Binary masking - 0 is healthy, 1 (or any non-zero) is affected
        # Check if the data is numeric and contains only 0s and 1s
        if pd.api.types.is_numeric_dtype(affected_series):
            unique_vals = affected_series.dropna().unique()
            # If binary (0 and 1), treat 0 as healthy
            if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                binary_mask = (affected_series == 0) | (affected_series == 0.0)
                healthy_mask = healthy_mask | binary_mask
        
        # Case 3: String labels - the whole label must be one of HEALTHY_LABELS;
        # labels that only look like one (e.g. 'healthy subject') raise an error
        if affected_series.dtype == object or pd.api.types.is_string_dtype(affected_series):
            _check_unclear_healthy_labels(affected_series)
            string_mask = affected_series.notna()
            for idx in affected_series[string_mask].index:
                if _is_healthy_label(affected_series[idx]):
                    healthy_mask[idx] = True
        
        # Combine all masks
        healthy_mask = healthy_mask | none_mask
        
        filtered_data = data[healthy_mask].copy()
        n_healthy = len(filtered_data)
        n_total = len(data)
        
        print(f"Using {n_healthy} healthy subjects out of {n_total} total subjects for evaluation")
        
        if n_healthy == 0:
            raise ValueError("No healthy subjects found in the data after filtering")
        
        return filtered_data



    def evaluate(self, test_data, train_data, func_name=None, handle_outliers=True, affected=None,
                affected_col_name='affected', use_transfer=False, gam_refit_path=None, adjustment_covariates=None,
                params_to_adjust=None, treat_missing_as_healthy=False):
        """
        Calculate the six GAMLSS evaluation metrics for model assessment.
        
        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data for evaluation
        - train_data (pandas.DataFrame): DataFrame containing the training data used for model fitting
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - handle_outliers (bool): Whether to apply censoring for extreme values (default is True)
        - affected (array-like, optional): Array indicating affected status. If None, attempts to use column specified by `affected_col_name` from test_data (default is None)
        - affected_col_name (str): Name of the column in test_data to use for identifying healthy subjects. Only used if `affected` parameter is None (default is 'affected')
        - use_transfer (bool): If True, use site transfer adjustments for predictions and z-scores. Requires gam_refit_path to be provided.
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required when use_transfer=True. Should be obtained from multisite_transfer() results.
        - adjustment_covariates (list of str or None, optional): Column names in test_data used as covariates in the adj model. Only used if use_transfer=True. Required when the transfer model was fitted with covariates: leaving it out then raises an error (default is None).
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - treat_missing_as_healthy (bool): Count subjects with a missing affected status
            (NaN or None) as healthy. Default False, which raises a ValueError instead.
            The string 'None' is always healthy.
        Returns:
        - pandas.DataFrame: DataFrame containing the six evaluation metrics
        """
        func_name = self._func_name(func_name)
        import io
        import math
        from contextlib import redirect_stdout, redirect_stderr
        
        # Validate transfer parameters
        if use_transfer:
            if gam_refit_path is None:
                raise ValueError("gam_refit_path must be provided when use_transfer=True")
            if not os.path.exists(gam_refit_path):
                raise FileNotFoundError(f"Transfer model not found: {gam_refit_path}")

        # Handle affected parameter for filtering to healthy subjects
        filtered_test_data = self._filter_healthy_subjects(test_data, affected, affected_col_name,
                                                           treat_missing_as_healthy)
        
        x_vals = self.x_vals
        y_val = self.y_val
        columns = x_vals + [y_val]

        # Get predictions and z-scores using filtered data
        if use_transfer:
            from normgamlss.site_transfer_utils import get_transfer_predictions_and_zscores
            predictions, z_scores = get_transfer_predictions_and_zscores(
                self, gam_refit_path, filtered_test_data, train_data, func_name, transform=True,
                params_to_adjust=params_to_adjust, adjustment_covariates=adjustment_covariates
            )
        else:
            predictions = self.predict_all(filtered_test_data, train_data, transform=True)
            z_scores = self.z_score(filtered_test_data, train_data, func_name)
        
        param_names = predictions.columns  # Used later for parameter looping

        # rows without a z-score (missing outcome or input, unseen site) are left out of the
        # metrics, with a warning (before, one such row made the metrics NaN)
        z_scores = np.asarray(z_scores, dtype=float)
        usable = np.isfinite(z_scores) & predictions.notna().all(axis=1).values
        if not usable.all():
            if not usable.any():
                raise ValueError("evaluate: no healthy subject has a z-score (missing outcome or inputs, "
                                 "or sites the model does not know), so no metric can be computed.")
            warnings.warn(f"evaluate: {int((~usable).sum())} of {len(usable)} healthy subject(s) have no z-score "
                          f"(missing outcome or input, or a site the model does not know) and are left out "
                          f"of the metrics.", UserWarning, stacklevel=2)
            filtered_test_data = filtered_test_data.loc[usable]
            predictions = predictions.loc[usable].reset_index(drop=True)
            z_scores = z_scores[usable]

        train_data_name = f"{self.model_name}_traindata"
        test_data_name = f"{self.model_name}_newdata"
        
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data.loc[:,columns])
            r_test_data = robjects.conversion.py2rpy(filtered_test_data.loc[:,columns])
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data
            robjects.globalenv['z_scores'] = robjects.FloatVector(z_scores)
            
            # Set parameters for R calculations
            for param in param_names:
                param_pred = predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])
            
            # Calculate number of samples for normality test selection
            n_samples = len(z_scores)
            _ensure_safe_dist()
            
            # Suppress R output
            captured_output = io.StringIO()
            with redirect_stdout(captured_output), redirect_stderr(captured_output):
                r_code = f"""
                library(gamlss.dist)
                
                # 1. Z-scores statistics (already calculated)
                z_mean <- mean(z_scores)
                z_sd <- sd(z_scores)
                
                # 2. Calculate logarithmic score using density function
                log_densities <- .normgamlss_safe(d{func_name}, {test_data_name}${self.y_val}, {param_inputs}, log=TRUE)
                
                # Apply censoring for extreme values if handle_outliers is True
                log_densities_final <- log_densities
                """
                
                if handle_outliers:
                    r_code += """
                    log_densities_final[abs(z_scores) > 2.326348] <- log(0.02)
                    """
                
                r_code += f"""
                logscore <- mean(log_densities_final)
                
                # 3. Calculate skewness and kurtosis of z-scores (bias-corrected formulas)
                n <- length(z_scores)
                m1 <- mean(z_scores)
                m2 <- sum((z_scores - m1)^2)
                m3 <- sum((z_scores - m1)^3)
                m4 <- sum((z_scores - m1)^4)
                s1 <- sd(z_scores)
                
                # Bias-corrected skewness
                skewness <- n * m3 / ((n-1) * (n-2) * s1^3)
                
                # Bias-corrected excess kurtosis
                kurtosis <- (n * (n+1) * m4 - 3 * m2^2 * (n-1)) / ((n-1) * (n-2) * (n-3) * s1^4)
                
                # 4. Adaptive normality test based on sample size
                if (n <= 5000) {{
                    # Use Shapiro-Wilk test for smaller samples
                    normality_stat <- shapiro.test(z_scores)$statistic
                }} else {{
                    # Use Anderson-Darling test for larger samples. The statistic is
                    # computed as in nortest::ad.test, so that package is not needed
                    # (installing it at run time asked for a CRAN mirror, and hung
                    # in jobs without input)
                    ad_x <- sort(z_scores[complete.cases(z_scores)])
                    ad_n <- length(ad_x)
                    ad_logp1 <- pnorm((ad_x - mean(ad_x)) / sd(ad_x), log.p = TRUE)
                    ad_logp2 <- pnorm(-(ad_x - mean(ad_x)) / sd(ad_x), log.p = TRUE)
                    normality_stat <- -ad_n - mean((2 * seq_len(ad_n) - 1) * (ad_logp1 + rev(ad_logp2)))
                }}
                
                # Create results data frame
                results <- data.frame(
                    Metric = c("Z_Scores_Mean", "Z_Scores_SD", "Logarithmic_Score", "Skewness", "Kurtosis", "Normality_Test_Statistic"),
                    Value = c(z_mean, z_sd, logscore, skewness, kurtosis, as.numeric(normality_stat))
                )
                results
                """

                # (the outcome is named in the code itself: replacing 'y' again turned y.thick
                # into y.thick.thick)
                results_r = robjects.r(r_code)
        
        # Convert to pandas DataFrame
        with localconverter(robjects.default_converter + pandas2ri.converter):
            results_df = robjects.conversion.rpy2py(results_r)
        
        # Clean up R environment
        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        robjects.r('rm(z_scores)')
        for param in param_names:
            robjects.r(f'rm({param})')
        
        return results_df


    def evaluate_ml(self, test_data, train_data, transform=True, verbose=False, affected=None,
                    affected_col_name='affected', use_transfer=False, gam_refit_path=None, adjustment_covariates=None,
                    params_to_adjust=None, treat_missing_as_healthy=False):
        """
        Calculate machine learning evaluation metrics for model assessment.
        
        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data for evaluation
        - train_data (pandas.DataFrame): DataFrame containing the training data used for model fitting
        - transform (bool): Whether to apply transformations for predictions (default is True)
        - verbose (bool): Whether to print detailed information (default is False)
        - affected (array-like, optional): Array indicating affected status. If None, attempts to use column specified by `affected_col_name` from test_data (default is None)
        - affected_col_name (str): Name of the column in test_data to use for identifying healthy subjects. Only used if `affected` parameter is None (default is 'affected')
        - use_transfer (bool): If True, use site transfer adjustments for predictions and z-scores. Requires gam_refit_path to be provided.
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required when use_transfer=True. Should be obtained from multisite_transfer() results.
        - adjustment_covariates (list of str or None, optional): Column names in test_data used as covariates in the adj model. Only used if use_transfer=True. Required when the transfer model was fitted with covariates: leaving it out then raises an error (default is None).
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - treat_missing_as_healthy (bool): Count subjects with a missing affected status
            (NaN or None) as healthy. Default False, which raises a ValueError instead.
            The string 'None' is always healthy.
        Returns:
        - pandas.DataFrame: DataFrame containing the ML evaluation metrics
        """
        import io
        from contextlib import redirect_stdout, redirect_stderr
        
        # Validate transfer parameters
        if use_transfer:
            if gam_refit_path is None:
                raise ValueError("gam_refit_path must be provided when use_transfer=True")
            if not os.path.exists(gam_refit_path):
                raise FileNotFoundError(f"Transfer model not found: {gam_refit_path}")
        
        # the metrics need the observed values (before: KeyError)
        if self.y_val not in test_data.columns:
            raise ValueError(f"The column '{self.y_val}' is not present in the test data: evaluate_ml needs the observed values.")

        # Handle affected parameter
        filtered_test_data = self._filter_healthy_subjects(test_data, affected, affected_col_name,
                                                           treat_missing_as_healthy)
        
        # Get predictions (with or without transfer)
        if use_transfer:
            from normgamlss.site_transfer_utils import get_transfer_predictions
            predictions = get_transfer_predictions(
                self, gam_refit_path, filtered_test_data, train_data, transform=transform,
                params_to_adjust=params_to_adjust, adjustment_covariates=adjustment_covariates
            )
        else:
            predictions = self.predict_all(filtered_test_data, train_data, transform=transform, verbose=verbose)

        # Extract mu predictions (main parameter for point estimates)
        if 'mu_pred' in predictions.columns:
            y_pred = predictions['mu_pred'].values
        elif 'mu' in predictions.columns:
            y_pred = predictions['mu'].values
        else:
            # Fallback to first column if mu not found
            y_pred = predictions.iloc[:, 0].values
            if verbose:
                print(f"Warning: 'mu' parameter not found. Using {predictions.columns[0]} for predictions.")
        
        # Get observed values from filtered data
        y_true = filtered_test_data[self.y_val].values

        # rows without an observed value or a prediction are left out of the metrics, with a
        # warning (before, one such row made every metric NaN)
        usable = (np.isfinite(pd.to_numeric(pd.Series(y_true), errors='coerce').values) &
                  np.isfinite(np.asarray(y_pred, dtype=float))) if len(y_true) == len(y_pred) else None
        if usable is not None and not usable.all():
            if not usable.any():
                raise ValueError("evaluate_ml: no healthy subject has both an observed value and a prediction, "
                                 "so no metric can be computed.")
            warnings.warn(f"evaluate_ml: {int((~usable).sum())} of {len(usable)} healthy subject(s) have a missing "
                          f"outcome or no prediction (missing input, or a site the model does not know) and are "
                          f"left out of the metrics.", UserWarning, stacklevel=2)
            y_true, y_pred = y_true[usable], np.asarray(y_pred)[usable]
        
        # Check for length mismatch
        if len(y_true) != len(y_pred):
            raise ValueError(f"Length mismatch: observed values ({len(y_true)}) vs predicted values ({len(y_pred)})")
        
        # Calculate ML metrics
        # Mean Absolute Error
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Mean Squared Error  
        mse = np.mean((y_true - y_pred)**2)
        
        # Root Mean Squared Error
        rmse = np.sqrt(mse)
        
        # R-squared
        ss_res = np.sum((y_true - y_pred)**2)
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        
        # Mean Absolute Percentage Error (handle division by zero)
        mask = y_true != 0
        if np.any(mask):
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = np.nan
            if verbose:
                print("Warning: All observed values are zero. MAPE cannot be calculated.")
        
        # Mean Error (Bias)
        mean_error = np.mean(y_pred - y_true)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'Metric': [
                'MAE', 
                'MSE', 
                'RMSE', 
                'R_Squared', 
                'MAPE', 
                'Mean_Error'
            ],
            'Value': [
                mae, 
                mse, 
                rmse, 
                r_squared, 
                mape, 
                mean_error
            ]
        })
        
        if verbose:
            print("ML Evaluation Metrics:")
            print(f"MAE: {mae:.6f}")
            print(f"MSE: {mse:.6f}")
            print(f"RMSE: {rmse:.6f}")
            print(f"R²: {r_squared:.6f}")
            print(f"MAPE: {mape:.2f}%")
            print(f"Mean Error (Bias): {mean_error:.6f}")
        
        return results_df


    def evaluate_detailed(self, test_data, train_data, func_name=None, handle_outliers=True, 
                        transform=True, verbose=False, affected=None, affected_col_name='affected',
                        use_transfer=False, gam_refit_path=None, adjustment_covariates=None,
                        params_to_adjust=None, treat_missing_as_healthy=False):
        """
        Calculate comprehensive evaluation metrics combining GAMLSS-specific, ML, and information criteria metrics.
        
        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data for evaluation
        - train_data (pandas.DataFrame): DataFrame containing the training data used for model fitting
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - handle_outliers (bool): Whether to apply censoring for extreme values in GAMLSS metrics (default is True)
        - transform (bool): Whether to apply transformations for predictions (default is True)
        - verbose (bool): Whether to print detailed information (default is False)
        - affected (array-like, optional): Array indicating affected status. If None, attempts to use column specified by `affected_col_name` from test_data (default is None)
        - affected_col_name (str): Name of the column in test_data to use for identifying healthy subjects. Only used if `affected` parameter is None (default is 'affected')
        - use_transfer (bool): If True, use site transfer adjustments for predictions and z-scores. Requires gam_refit_path to be provided.
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required when use_transfer=True. Should be obtained from multisite_transfer() results.
        - adjustment_covariates (list of str or None, optional): Column names in test_data used as covariates in the adj model. Only used if use_transfer=True. Required when the transfer model was fitted with covariates: leaving it out then raises an error (default is None).
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - treat_missing_as_healthy (bool): Count subjects with a missing affected status
            (NaN or None) as healthy. Default False, which raises a ValueError instead.
            The string 'None' is always healthy.
        Returns:
        - pandas.DataFrame: DataFrame containing all evaluation metrics organized by category
        """
        func_name = self._func_name(func_name)
        
        # The metric blocks below turn any error into NaN metrics, so check the
        # affected status first: a missing or unclear status has to stop here
        status = affected
        if status is None and affected_col_name in test_data.columns:
            status = test_data[affected_col_name].values
        if status is not None:
            if len(status) == len(test_data):
                status = _match_affected(status, test_data)
            _check_missing_status(status, treat_missing_as_healthy)
            _check_unclear_healthy_labels(status)

        if verbose:
            print("=" * 60)
            print("COMPREHENSIVE MODEL EVALUATION")
            print("=" * 60)
        
        try:
            # Get GAMLSS-specific metrics
            if verbose:
                print("\n1. GAMLSS-SPECIFIC METRICS")
                print("-" * 30)
            
            gamlss_metrics = self.evaluate(
                test_data=test_data, 
                train_data=train_data, 
                func_name=func_name, 
                handle_outliers=handle_outliers,
                affected=affected,
                affected_col_name=affected_col_name,
                use_transfer=use_transfer, 
                gam_refit_path=gam_refit_path,
                adjustment_covariates=adjustment_covariates,
                params_to_adjust=params_to_adjust,
                treat_missing_as_healthy=treat_missing_as_healthy
            )
            
            if verbose:
                for _, row in gamlss_metrics.iterrows():
                    print(f"{row['Metric']}: {row['Value']:.6f}")
        
        except Exception as e:
            if verbose:
                print(f"Error calculating GAMLSS metrics: {e}")
            # the metrics become NaN; say why also when verbose=False (it was silent)
            warnings.warn(f"evaluate_detailed: the GAMLSS metrics could not be computed and are NaN "
                          f"({type(e).__name__}: {' '.join(str(e).split())[:300]})", UserWarning, stacklevel=2)
            # Create empty DataFrame with expected structure if GAMLSS metrics fail
            gamlss_metrics = pd.DataFrame({
                'Metric': ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 
                        'Skewness', 'Kurtosis', 'Normality_Test_Statistic'],
                'Value': [np.nan] * 6
            })
        
        try:
            # Get ML metrics
            if verbose:
                print("\n2. MACHINE LEARNING METRICS")
                print("-" * 30)
            
            ml_metrics = self.evaluate_ml(
                test_data=test_data, 
                train_data=train_data, 
                transform=transform, 
                verbose=verbose if verbose else False,  # Avoid double printing
                affected=affected,
                affected_col_name=affected_col_name,
                use_transfer=use_transfer, 
                gam_refit_path=gam_refit_path,
                adjustment_covariates=adjustment_covariates,
                params_to_adjust=params_to_adjust,
                treat_missing_as_healthy=treat_missing_as_healthy
            )
            
        
        except Exception as e:
            if verbose:
                print(f"Error calculating ML metrics: {e}")
            # the metrics become NaN; say why also when verbose=False (it was silent)
            warnings.warn(f"evaluate_detailed: the ML metrics could not be computed and are NaN "
                          f"({type(e).__name__}: {' '.join(str(e).split())[:300]})", UserWarning, stacklevel=2)
            # Create empty DataFrame with expected structure if ML metrics fail
            ml_metrics = pd.DataFrame({
                'Metric': ['MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error'],
                'Value': [np.nan] * 6
            })
        
        try:
            # Get Information Criteria
            if verbose:
                print("\n3. INFORMATION CRITERIA")
                print("-" * 30)
            
            import io
            from contextlib import redirect_stdout, redirect_stderr
            
            # Suppress R output
            captured_output = io.StringIO()
            with redirect_stdout(captured_output), redirect_stderr(captured_output):
                aic = stats.AIC(robjects.r[self.model_name])[0]
                bic = stats.BIC(robjects.r[self.model_name])[0]
            
            info_criteria = pd.DataFrame({
                'Metric': ['AIC', 'BIC'],
                'Value': [aic, bic]
            })
            
            if verbose:
                print(f"AIC: {aic:.2f}")
                print(f"BIC: {bic:.2f}")
        
        except Exception as e:
            if verbose:
                print(f"Error calculating Information Criteria: {e}")
            # the metrics become NaN; say why also when verbose=False (it was silent)
            warnings.warn(f"evaluate_detailed: the information criteria could not be computed and are NaN "
                          f"({type(e).__name__}: {' '.join(str(e).split())[:300]})", UserWarning, stacklevel=2)
            info_criteria = pd.DataFrame({
                'Metric': ['AIC', 'BIC'],
                'Value': [np.nan, np.nan]
            })
        
        # Combine results into a single DataFrame with category information
        combined_results = pd.DataFrame({
            'Category': (
                ['GAMLSS'] * len(gamlss_metrics) + 
                ['ML'] * len(ml_metrics) +
                ['Information_Criteria'] * len(info_criteria)
            ),
            'Metric': (
                gamlss_metrics['Metric'].tolist() + 
                ml_metrics['Metric'].tolist() +
                info_criteria['Metric'].tolist()
            ),
            'Value': (
                gamlss_metrics['Value'].tolist() + 
                ml_metrics['Value'].tolist() +
                info_criteria['Value'].tolist()
            )
        })
        
        if verbose:
            print("\n" + "=" * 60)
            print("SUMMARY BY CATEGORY")
            print("=" * 60)
            
            # Print summary by category
            for category in ['GAMLSS', 'ML', 'Information_Criteria']:
                category_data = combined_results[combined_results['Category'] == category]
                print(f"\n{category.replace('_', ' ')} METRICS:")
                print("-" * 20)
                
                for _, row in category_data.iterrows():
                    metric_name = row['Metric']
                    value = row['Value']
                    
                    if pd.isna(value):
                        print(f"{metric_name}: N/A")
                    elif metric_name == 'MAPE':
                        print(f"{metric_name}: {value:.2f}%")
                    elif metric_name in ['AIC', 'BIC']:
                        print(f"{metric_name}: {value:.2f}")
                    else:
                        print(f"{metric_name}: {value:.6f}")
            
            print("\n" + "=" * 60)
            
            # Print interpretation guidance
            print("\nINTERPRETATION GUIDANCE:")
            print("-" * 25)
            print("GAMLSS Metrics:")
            print("  • Z_Scores should have mean ≈ 0, SD ≈ 1")
            print("  • Skewness and Kurtosis should be close to 0")
            print("  • Higher Logarithmic_Score indicates better fit")
            print("  • Lower Normality_Test_Statistic suggests better normality")
            print("\nML Metrics:")
            print("  • Lower MAE, MSE, RMSE indicate better predictions")
            print("  • Higher R² (closer to 1) indicates better fit")
            print("  • Lower MAPE indicates better percentage accuracy")
            print("  • Mean_Error near 0 indicates unbiased predictions")
            print("\nInformation Criteria:")
            print("  • Lower AIC/BIC indicate better model selection")
            print("  • Use for comparing different models on same data")
        
        return combined_results



    def get_centile_position(self, test_data, train_data, observed_values=None, func_name=None, mode=None,
                            use_transfer=False, gam_refit_path=None, params_to_adjust=None,
                            adjustment_covariates=None):
        """
        Calculate the centile position (percentile) of observed values.
        
        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data with predictor variables.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - observed_values (array-like, optional): Observed values to calculate centiles for. 
        If None, uses test_data[self.y_val].
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - mode (str): How to calculate percentiles:
        - 'individual': Each test data row gets its own percentile
        - 'matrix': Calculate percentiles of each observed value against each parameter set
        - 'average': Use average parameters to get one percentile per observed value
        - None: Automatically select based on input (default)
        - use_transfer (bool): If True, use site transfer adjustments for percentile calculation (default is False)
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required if use_transfer=True.
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - adjustment_covariates (list of str or None, optional): Covariate columns the
            transfer was fitted with (site_transfer's adjustment_covariates). Only
            used if use_transfer=True; required when the adjustment model has
            covariate terms (an error is raised otherwise).
        
        Returns:
        - numpy.ndarray: Centile positions (0-100) for each observed value.
        """
        import os
        
        # Validate transfer parameters
        if use_transfer:
            if gam_refit_path is None:
                raise ValueError("gam_refit_path must be provided when use_transfer=True")
            if not os.path.exists(gam_refit_path):
                raise FileNotFoundError(f"Transfer model not found: {gam_refit_path}")
        
        if train_data is not None and self.y_val not in train_data.columns:
            raise ValueError(f"The column '{self.y_val}' is not present in the training data.")
        
        # Use CDF function (p + distribution) instead of quantile function
        cdf_func_name = 'p' + self._func_name(func_name)
        
        # Get the model predictions for distribution parameters (with or without transfer)
        if use_transfer:
            from normgamlss.site_transfer_utils import get_transfer_predictions
            predictions = get_transfer_predictions(
                self, gam_refit_path, test_data, train_data, transform=True,
                params_to_adjust=params_to_adjust,
                adjustment_covariates=adjustment_covariates
            )
        else:
            predictions = self.predict_all(test_data, train_data, transform=True)
        
        param_names = predictions.columns
        
        # If observed_values is not provided, use the y values from test_data
        if observed_values is None:
            if self.y_val not in test_data.columns:
                raise ValueError(f"The column '{self.y_val}' is not present in the test data and no observed_values were provided.")
            observed_values = test_data[self.y_val].values
            # When using test data's y values, always use 'individual' mode
            auto_mode = 'individual'
        elif isinstance(observed_values, (pd.Series, pd.DataFrame)):
            observed_values = observed_values.values
            auto_mode = 'matrix'  # Default for custom values
        elif not isinstance(observed_values, np.ndarray):
            observed_values = np.array(observed_values)
            auto_mode = 'matrix'  # Default for custom values
        else:
            auto_mode = 'matrix'  # Default for custom values
        
        # Set mode based on auto-detection if not specified
        if mode is None:
            mode = auto_mode
            
        # Make sure observed_values is a flat array
        observed_values = observed_values.flatten()
        
        # Length checks and warnings
        num_params = len(predictions[param_names[0]])
        if mode == 'individual' and len(observed_values) != num_params:
            print(f"Warning: For 'individual' mode, the number of observed values ({len(observed_values)}) " 
                f"must match the number of parameter sets ({num_params}).")
            print("Switching to 'matrix' mode automatically.")
            mode = 'matrix'
        
        # Convert to R objects
        train_data_name = f"{self.model_name}_traindata"
        test_data_name = f"{self.model_name}_newdata"
        
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data)
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data
            
            # Set the model parameters in R environment with proper names
            param_names_clean = []
            for param in param_names:
                param_pred = predictions[param].values
                param_clean = param.replace('_pred', '')
                param_names_clean.append(param_clean)
                # Use the clean parameter name in the R environment
                robjects.globalenv[param_clean] = robjects.FloatVector(param_pred)
            
            # Set the observed values
            robjects.globalenv['obs_values'] = robjects.FloatVector(observed_values)
            
            _ensure_safe_dist()
            _warn_missing_rows(predictions, observed_values if mode == 'individual' else None, "centile positions")
            # Create R code based on the mode
            if mode == 'individual':
                r_code = f"""
                # Calculate individual percentiles (one value per row)
                if (length(obs_values) == length({param_names_clean[0]})) {{
                    # One-to-one calculation
                    results <- numeric(length(obs_values))
                    for (i in seq_along(obs_values)) {{
                        # Calculate percentile for this observation using its own parameters
                        results[i] <- .normgamlss_safe({cdf_func_name},
                            obs_values[i],
                            {', '.join([f"{param}=({param}[i])" for param in param_names_clean])}
                        )
                    }}
                    # Return as percentiles (0-100 scale)
                    return(results * 100)
                }} else {{
                    stop("For 'individual' mode, the number of observed values must match the number of parameter sets.")
                }}
                """
            elif mode == 'matrix':
                r_code = f"""
                # Calculate matrix of percentiles (each observed value against each parameter set)
                results <- matrix(NA, nrow=length({param_names_clean[0]}), ncol=length(obs_values))
                
                # For each test data row
                for (i in seq_along({param_names_clean[0]})) {{
                    # For each observed value
                    for (j in seq_along(obs_values)) {{
                        # Calculate percentile for this observed value using params from row i
                        results[i, j] <- .normgamlss_safe({cdf_func_name},
                            obs_values[j], 
                            {', '.join([f"{param}=({param}[i])" for param in param_names_clean])}
                        )
                    }}
                }}
                # Return as percentiles (0-100 scale)
                return(results * 100)
                """
            elif mode == 'average':
                r_code = f"""
                # Calculate single percentile per observed value using average parameters
                # First calculate mean of each parameter
                {'; '.join([f"mean_{param} <- mean({param})" for param in param_names_clean])}
                
                # Then calculate percentiles using these means
                results <- numeric(length(obs_values))
                for (j in seq_along(obs_values)) {{
                    results[j] <- .normgamlss_safe({cdf_func_name},
                        obs_values[j],
                        {', '.join([f"{param}=mean_{param}" for param in param_names_clean])}
                    )
                }}
                # Return as percentiles (0-100 scale)
                return(results * 100)
                """
            else:
                raise ValueError("Mode must be one of: 'individual', 'matrix', 'average'")
            
            try:
                # Execute R code and get results
                percentiles = np.array(robjects.r(r_code))
            except Exception as e:
                print(f"Error executing R code: {str(e)}")
                print(f"Parameter names: {param_names_clean}")
                print(f"Available R objects: {robjects.r('ls()')}")
                raise
        
        # Clean up R environment
        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        for param in param_names_clean:
            robjects.r(f'rm({param})')
        robjects.r('rm(obs_values)')
        
        return percentiles


    def centiles(self, test_data, train_data, centiles=[3, 10, 25, 50, 75, 90, 97], func_name=None):
        """
        Calculate centiles for the test data.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - centiles (list): List of centiles to calculate (default is [3, 10, 25, 50, 75, 90, 97])
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.

        Returns:
        - numpy.ndarray: Centile values for the test data.
        """
        _check_centiles(centiles)
    
        if train_data is not None and self.y_val not in train_data.columns:
            raise ValueError(f"The column '{self.y_val}' is not present in the training data.")

        func_name = 'q' + self._func_name(func_name)
        predictions = self.predict_all(test_data, train_data, transform=True)
        param_names = predictions.columns
        
        train_data_name = f"{self.model_name}_traindata"
        test_data_name = f"{self.model_name}_newdata"

        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data)
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data

            for param in param_names:
                param_pred = predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

            centiles_r = robjects.FloatVector([c/100 for c in centiles])
            robjects.globalenv['centiles'] = centiles_r

            _ensure_safe_dist()
            _warn_missing_rows(predictions, None, "centiles")
            r_code = f"""
            centile_values <- sapply(centiles, function(p) {{
                .normgamlss_safe({func_name}, p, {param_inputs})
            }})
            centile_values
            """
            
            centile_values = np.array(robjects.r(r_code))

        # Remove the assigned variables
        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        for param in param_names:
            robjects.r(f'rm({param})')

        # one row per subject and one column per centile, also for a single subject (R gave a
        # plain vector of the centiles) or none (an empty table)
        if len(predictions) == 0:
            return np.empty((0, len(centiles)))
        return np.asarray(centile_values, dtype=float).reshape(len(predictions), len(centiles))


    def create_site_adjusted_data(self, train_data, reference_site, correction_col_name='site',
                                  model_train_data=None):
        """
        Robust site correction that handles various GAMLSS model configurations.

        The re() site effects of every parameter are removed. When the site only
        shifts mu of a location family (identity link), y is shifted by the effect;
        otherwise each value keeps its centile and is moved to the reference site's
        distribution.

        Parameters:
        - train_data (pd.DataFrame): Original training data
        - reference_site (str): Site to use as reference (all others adjusted to this)
        - correction_col_name (str): Name of the column containing site/group information (default: 'site')
        - model_train_data (pd.DataFrame, optional): the model's training data, needed for a
          full model when train_data is other data and the adjustment is not a plain shift

        Returns:
        - pd.DataFrame: Same as input with additional '{y_val}_adjusted' column
        """
        
        if correction_col_name not in train_data.columns:
            raise ValueError(f"Column '{correction_col_name}' not found in training data.")
        
        from normgamlss import direct_predict as _direct
        slim = _direct.is_slim(self.model_name)

        def extract_random_effects_from_parameter(param_name):
            """Extract random effects from a specific parameter (mu, sigma, nu, tau)"""
            if slim:   # a slim model keeps the per-level re() effects, not the lme fits
                return _direct.re_effects(self, param_name)
            try:
                r_code = f"""
                param_coefSmo <- {self.model_name}${param_name}.coefSmo
                
                if(is.null(param_coefSmo)) {{
                    list(found = FALSE, effects = data.frame(group = character(0), offset = numeric(0)))
                }} else {{
                    # Find all lme objects in this parameter
                    lme_positions <- c()
                    for(i in 1:length(param_coefSmo)) {{
                        if(inherits(param_coefSmo[[i]], "lme")) {{
                            lme_positions <- c(lme_positions, i)
                        }}
                    }}
                    
                    if(length(lme_positions) == 0) {{
                        list(found = FALSE, effects = data.frame(group = character(0), offset = numeric(0)))
                    }} else {{
                        # Try to extract random effects from each lme object
                        all_effects <- list()
                        
                        for(pos in lme_positions) {{
                            lme_obj <- param_coefSmo[[pos]]
                            
                            # Method 1: Try ranef()
                            tryCatch({{
                                re <- ranef(lme_obj)
                                
                                # Handle different ranef return types
                                if(is.data.frame(re)) {{
                                    re_df <- re
                                    re_df$group <- rownames(re_df)
                                }} else if(is.list(re)) {{
                                    # If ranef returns a list, find the correction column
                                    correction_key <- NULL
                                    for(name in names(re)) {{
                                        if(grepl("{correction_col_name}", name, ignore.case = TRUE) || 
                                        grepl("as\\\\.factor\\\\({correction_col_name}\\\\)", name)) {{
                                            correction_key <- name
                                            break
                                        }}
                                    }}
                                    
                                    if(!is.null(correction_key)) {{
                                        re_matrix <- as.matrix(re[[correction_key]])
                                        re_df <- data.frame(
                                            offset = re_matrix[,1],
                                            group = rownames(re_matrix)
                                        )
                                    }} else {{
                                        re_df <- data.frame(group = character(0), offset = numeric(0))
                                    }}
                                }} else {{
                                    re_df <- data.frame(group = character(0), offset = numeric(0))
                                }}
                                
                                # Standardize column names
                                if(ncol(re_df) >= 2) {{
                                    colnames(re_df)[1] <- "offset"
                                    if(!"group" %in% colnames(re_df)) {{
                                        re_df$group <- rownames(re_df)
                                    }}
                                }}
                                
                                all_effects[[length(all_effects) + 1]] <- re_df
                            }}, error = function(e) {{
                                # Method 2: Try direct coefficient access
                                tryCatch({{
                                    if("coefficients" %in% names(lme_obj) && 
                                    "random" %in% names(lme_obj$coefficients)) {{
                                        random_coefs <- lme_obj$coefficients$random
                                        
                                        correction_key <- NULL
                                        for(name in names(random_coefs)) {{
                                            if(grepl("{correction_col_name}", name, ignore.case = TRUE) || 
                                            grepl("as\\\\.factor\\\\({correction_col_name}\\\\)", name)) {{
                                                correction_key <- name
                                                break
                                            }}
                                        }}
                                        
                                        if(!is.null(correction_key)) {{
                                            coef_matrix <- as.matrix(random_coefs[[correction_key]])
                                            re_df <- data.frame(
                                                offset = coef_matrix[,1],
                                                group = rownames(coef_matrix)
                                            )
                                            all_effects[[length(all_effects) + 1]] <- re_df
                                        }}
                                    }}
                                }}, error = function(e2) {{
                                    # Method 3: Try alternative extraction methods
                                    # (could add more methods here if needed)
                                }})
                            }})
                        }}
                        
                        # Combine all effects found
                        if(length(all_effects) > 0) {{
                            combined_effects <- do.call(rbind, all_effects)
                            if(nrow(combined_effects) > 0) {{
                                list(found = TRUE, effects = combined_effects)
                            }} else {{
                                list(found = FALSE, effects = data.frame(group = character(0), offset = numeric(0)))
                            }}
                        }} else {{
                            list(found = FALSE, effects = data.frame(group = character(0), offset = numeric(0)))
                        }}
                    }}
                }}
                """
                
                return robjects.r(r_code)
                
            except Exception as e:
                print(f"Error extracting from {param_name}: {e}")
                return robjects.r("list(found = FALSE, effects = data.frame(group = character(0), offset = numeric(0)))")
        
        # Try to extract random effects from all parameters
        print(f"=== Robust Random Effects Extraction for '{correction_col_name}' ===")

        # every parameter: a site effect in sigma (nu, tau) changes the spread or shape,
        # which a shift of y alone cannot remove (fixed parameters have no effects)
        parameters = list(robjects.r(f"{self.model_name}$parameters"))
        site_effects = {}

        for param in parameters:
            print(f"\nChecking {param} parameter...")
            
            try:
                result = extract_random_effects_from_parameter(param)
                
                with localconverter(robjects.default_converter + pandas2ri.converter):
                    result_py = robjects.conversion.rpy2py(result)
                
                if result_py['found'][0]:  # R's TRUE becomes array([True])
                    effects_df = result_py['effects']
                    
                    if len(effects_df) > 0 and not effects_df.empty:
                        print(f"Found random effects in {param} parameter:")
                        print(effects_df)
                        site_effects[param] = dict(zip(effects_df['group'].astype(str), effects_df['offset']))
                    else:
                        print(f"No effects found in {param}")
                else:
                    print(f"No random effects in {param}")
                    
            except Exception as e:
                print(f"Error in {param}: {e}")
                continue
        
        # Handle case where no random effects were found
        if not site_effects:
            print(f"\n  No random effects found for '{correction_col_name}' in any parameter.")
            print("Adding original y values as adjusted column.")
            warnings.warn(
                f"create_site_adjusted_data: no re() effects of '{correction_col_name}' found in the model "
                f"(e.g. site entered as a fixed factor or random()); '{self.y_val}_adjusted' is the "
                f"unadjusted outcome.", UserWarning, stacklevel=2)
            adjusted_data = train_data.copy()
            adjusted_data[f'{self.y_val}_adjusted'] = adjusted_data[self.y_val]
            return adjusted_data
        
        print(f"\n Using random effects from {', '.join(site_effects)} parameter(s)")
        
        # Create adjusted training data
        adjusted_data = train_data.copy()
        adjusted_data[f'{self.y_val}_adjusted'] = adjusted_data[self.y_val].copy()
        
        # The model's levels are R's factor labels (text); the data's codes are matched to
        # them as text, so numeric site codes (1, 2, 3) are adjusted too (before, they never
        # matched and nothing was adjusted)
        def level(v):
            if isinstance(v, (bool, np.bool_)):
                return "TRUE" if v else "FALSE"
            if isinstance(v, (float, np.floating)) and float(v).is_integer():
                return str(int(v))
            return str(v)

        # Get reference site offset; a reference the model does not have is an error (it
        # used to fall back to the first site without a warning)
        first = next(iter(site_effects.values()))
        ref = level(reference_site)
        if any(ref not in eff for eff in site_effects.values()):
            raise ValueError(f"Reference {correction_col_name} '{reference_site}' is not a level of the model's "
                             f"{correction_col_name} effects. Available: {list(first.keys())}")
        
        for param, eff in site_effects.items():
            print(f"\n Using '{reference_site}' as reference {correction_col_name} "
                  f"({param} offset = {eff[ref]:.6f})")
        
        # Per-row site effect relative to the reference, on each parameter's link scale
        # (0 for a group the model does not have: no adjustment, as before)
        print(f"\n Applying site corrections:")
        sites = adjusted_data[correction_col_name].values
        deltas = {param: np.zeros(len(adjusted_data)) for param in site_effects}
        for group in adjusted_data[correction_col_name].unique():
            group_mask = sites == group
            n_samples = group_mask.sum()
            if all(level(group) in eff for eff in site_effects.values()):
                for param, eff in site_effects.items():
                    deltas[param][group_mask] = eff[level(group)] - eff[ref]
                print(f"  {group}: " + ", ".join(f"{p} offset = {d[group_mask][0]:.6f}" for p, d in deltas.items())
                      + f", n = {n_samples}")
            else:
                print(f"  {group}: not in model, no adjustment applied, n = {n_samples}")
        
        y_col = f'{self.y_val}_adjusted'
        moved = np.zeros(len(adjusted_data), dtype=bool)
        for d in deltas.values():
            moved |= d != 0
        family = robjects.r(f"{self.model_name}$family")[0]
        link_of = {p: robjects.r(f'{self.model_name}${p}.link')[0] for p in site_effects}
        _ensure_site_adjust()
        
        if set(site_effects) == {'mu'} and link_of['mu'] == 'identity' and \
                self._mu_shifts_distribution(family, train_data, slim):
            # mu only moves the whole distribution (NO, SHASH, TF, ...): subtracting the
            # site effect from y is exact, and is what this function has always done
            adjusted_data[y_col] = adjusted_data[y_col] - deltas['mu']
            method = "shift"
        elif moved.any():
            # any other case (log link, mu a scale parameter as in GA or BCT, effects in
            # sigma/nu/tau): keep each person's centile and read the value at the
            # reference site, y_adj = F_ref^-1(F_own(y)); this needs the person's own
            # predicted distribution
            rows = adjusted_data.loc[moved]
            if slim:
                own = self.predict_all(rows, None, transform=True)
            else:
                n_model = int(robjects.r(f"{self.model_name}$N")[0])
                if model_train_data is None and len(train_data) != n_model:
                    raise ValueError(
                        f"create_site_adjusted_data: for a {family} model with these site effects the "
                        f"adjustment needs each row's predicted distribution, and predicting from the full "
                        f"model needs its training data. train_data has {len(train_data)} rows but the "
                        f"model was fitted on {n_model}: pass the model's training data as model_train_data.")
                own = self.predict_all(rows, train_data if model_train_data is None else model_train_data,
                                       transform=True)
            own_r = robjects.ListVector({c.replace('_pred', ''): robjects.FloatVector(own[c].values.astype(float))
                                         for c in own.columns})
            delta_r = robjects.ListVector({p: robjects.FloatVector(d[moved]) for p, d in deltas.items()})
            y_rows = robjects.FloatVector(pd.to_numeric(rows[self.y_val], errors='coerce').values.astype(float))
            mapped = np.array(robjects.r['.normgamlss_site_map'](
                family, y_rows, own_r, delta_r, robjects.ListVector(link_of)), dtype=float)
            unmapped = np.isnan(mapped) & np.isfinite(np.asarray(y_rows, dtype=float)) & ~own.isna().any(axis=1).values
            if unmapped.any():
                converged = bool(robjects.r(f"isTRUE({self.model_name}$converged)")[0])
                warnings.warn(
                    f"create_site_adjusted_data: {int(unmapped.sum())} row(s) could not be moved to the reference "
                    f"site: the {family} model's own distribution functions do not give back their observed values "
                    f"(q(p(y)) != y), as happens with non-converged or degenerate fits (this model converged: "
                    f"{converged}). Their "
                    f"'{y_col}' values are NaN; check the fit.", stacklevel=2)
            adjusted_data[y_col] = adjusted_data[y_col].astype(float)
            adjusted_data.loc[moved, y_col] = mapped
            method = "centile-preserving"
        else:
            method = "none needed"
        
        print(f"\n Site correction completed ({method}). Added column '{y_col}'")
        
        # Verification step
        print(f"\n Verification:")
        original_mean = adjusted_data[self.y_val].mean()
        adjusted_mean = adjusted_data[y_col].mean()
        print(f"  Original mean: {original_mean:.6f}")
        print(f"  Adjusted mean: {adjusted_mean:.6f}")
        print(f"  Mean difference: {adjusted_mean - original_mean:.6f}")
        
        return adjusted_data

    def _mu_shifts_distribution(self, family, data, slim):
        """
        True if changing mu moves the whole distribution by the same amount at the
        model's own parameter values (location families such as NO, SHASH, TF), so
        that removing a site effect on mu is a plain shift of y.
        """
        if slim:
            pars = self.predict_all(data.head(20), None, transform=True)
            pars = robjects.ListVector({c.replace('_pred', ''): robjects.FloatVector(pars[c].values.astype(float))
                                        for c in pars.columns})
        else:
            pars = robjects.r(f'local({{ m <- {self.model_name}; k <- seq_len(min(20, m$N))\n'
                              f'  setNames(lapply(m$parameters, function(p) m[[paste0(p, ".fv")]][k]), m$parameters) }})')
        return bool(robjects.r['.normgamlss_mu_shifts'](family, pars)[0])

    def _model_factor_vars(self):
        """
        Variables the model formulas use as a factor or grouping variable
        (as.factor(x), factor(x), re(...|x), random(x)), even when stored as numbers.
        """
        txt = str(robjects.r(f'''local({{ m <- {self.model_name}
            fo <- lapply(m$parameters, function(p) tryCatch(formula(m, what = p), error = function(e) NULL))
            paste(unlist(lapply(Filter(Negate(is.null), fo), deparse, width.cutoff = 500L)), collapse = " ") }})''')[0])
        out = set()
        for v in self.x_vals:
            ev = re.escape(v)
            if re.search(rf'(?:as\.)?factor\(\s*{ev}\s*\)|random\(\s*{ev}\b|\|\s*{ev}\b', txt):
                out.add(v)
        return out

    ## Function to correct the name of centiles in the plot_centile function
    def _get_ordinal_suffix(self, number):
        """
        Get the correct ordinal suffix for a number.
        
        Parameters:
        - number (int): The number to get ordinal suffix for
        
        Returns:
        - str: The number with correct ordinal suffix (e.g., '1st', '2nd', '3rd', '4th')
        """
        if 10 <= number % 100 <= 20:  # Special case for 11th, 12th, 13th
            suffix = 'th'
        else:
            suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th')
        return f'{number}{suffix}'


    def plot_centiles(self, test_data, train_data, centiles=[3, 10, 25, 50, 75, 90, 97], 
                    func_name=None, affected=None, variables_to_split=None, 
                    x_axis={'age': 'Age'}, additional_global_vars=None, 
                    plot_scatter=True, plot_all_data=False, subset_scatter=None, site_correction=False, 
                    correction_col_name='site', figsize=(8, 5), save_image=None, file_name=None, 
                    dpi=300, font_size=[15, 13, 13, 11],
                    use_transfer=False, gam_refit_path=None,
                    centile_color=None, save_pdf=False, ax=None,
                    params_to_adjust=None, adjustment_covariates=None):

        """ 
        Plot centiles against age with centile lines and optional outlier identification.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - train_data (pandas.DataFrame): DataFrame containing the training data.
        - centiles (list): List of centiles to plot (default is [3, 10, 25, 50, 75, 90, 97])
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - affected (numpy.ndarray, optional): Array of binary values indicating affected status.
        - variables_to_split (dict, optional): Dictionary of variables and their values to split the plot by.
        - x_axis (dict): Dictionary with column name as key and display name as value for x-axis.
        - additional_global_vars (dict, optional): Dictionary of variables with their fixed values to use instead of mean/mode (e.g., {'site': 'ABCD', 'scanner': 'XYZ'})
        - plot_scatter (bool, optional): To enable or disable scatter plot in centile plot
        - plot_all_data (bool): If False, filter test data to match specified values. If True, use all test data (default is False)
        - subset_scatter (list, optional): List of variable names to use for filtering scatter data from fixed variables (e.g., ['site', 'scanner'])
        - site_correction (bool): If True, apply site correction to test data. Requires plot_all_data=True (default is False)
        - correction_col_name (str): Name of the column containing site/group information for correction (default is 'site')
        - figsize (tuple): Figure size as (width, height) (default is (8, 5))
        - save_image (str, optional): Folder path to save the image (default is None)
        - file_name (str, optional): File name for the saved image (default is None) 
        - dpi (int): DPI for the saved image (default is 300)
        - font_size (list): Font sizes for [title, x-axis, y-axis, legend] (default is [12, 10, 10, 8])
        - use_transfer (bool): If True, use site transfer adjustments for centile calculation (default is False)
        - gam_refit_path (str, optional): Path to saved adjustment model (.rds file). Required if use_transfer=True. Should be from site_transfer().
        - centile_color (str, optional): Hex color for the centile fan/median line.
            Defaults to a colorblind-safe blue.
        - save_pdf (bool): If True, additionally save a vector .pdf copy
            alongside the primary saved image (default is False).
        - ax (matplotlib.axes.Axes, optional): Existing Axes to draw into,
            for composing this plot into your own figure/subplot grid, e.g.
            fig, axes = plt.subplots(1, 2); model.plot_centiles(..., ax=axes[0]).
            Only valid when this call produces exactly one plot (i.e.
            variables_to_split is None, or resolves to a single combination
            with data) -- raises ValueError otherwise, since multiple plots
            can't be drawn into one Axes. If provided, this function draws
            into it instead of creating its own figure, and skips
            plt.show()/save_image (you control display and saving). If None
            (default), behavior is unchanged from before.
        - params_to_adjust (list of str or None, optional): Parameters the transfer
            adjusted. Only used if use_transfer=True. If None (default), read from
            the adjustment model itself; if given, must match site_transfer's.
        - adjustment_covariates (list of str or None, optional): Covariate columns the
            transfer was fitted with (site_transfer's adjustment_covariates). Only
            used if use_transfer=True; required when the adjustment model has
            covariate terms (an error is raised otherwise).
            The centile curves are drawn at one value of each covariate: the value
            in additional_global_vars if given there (e.g. {'field_strength': '3T'}),
            otherwise the mode (categorical) or mean (continuous) of test_data. A
            covariate listed in variables_to_split gets one plot per value instead.

        Returns:
        - If exactly one plot was produced: (fig, ax) -- the matplotlib
          Figure and Axes used, so you can keep customizing after this call
          (ax.set_ylim(...), fig.savefig(...), etc.) even when ax=None.
        - If variables_to_split produced multiple plots: a dict mapping a
          string description of each combination to its own (fig, ax) pair.
        """
        func_name = self._func_name(func_name)
        import os
        
        # Validate transfer parameters
        if use_transfer and gam_refit_path is None:
            raise ValueError("gam_refit_path must be provided when use_transfer=True")
        
        if use_transfer and not os.path.exists(gam_refit_path):
            raise FileNotFoundError(f"Transfer model not found: {gam_refit_path}")

        # Error checking
        if site_correction and not plot_all_data:
            raise ValueError("site_correction=True requires plot_all_data=True because site correction needs data from multiple sites")
        
        if site_correction and correction_col_name not in test_data.columns:
            raise ValueError(f"site_correction=True requires a '{correction_col_name}' column in test_data. Either set site_correction=False or ensure your data has a '{correction_col_name}' column")

        factor_vars = self._model_factor_vars()

        def is_categorical(series):
            # also a numeric code the model uses as a factor (e.g. integer site in re(...|as.factor(site))):
            # its mean is not a level the model knows
            return series.dtype == 'object' or series.nunique() < 10 or series.name in factor_vars

        # Calculate global stats for all variables in self.x_vals except x-axis variable
        x_col = list(x_axis.keys())[0]
        global_stats = {}

        # Get all variables that need fixed values (all x_vals except x-axis and variables_to_split)
        variables_to_fix = []
        split_vars = set(variables_to_split.keys()) if variables_to_split else set()

        for var in self.x_vals:
            if var != x_col and var not in split_vars:
                variables_to_fix.append(var)

        # Calculate global stats for each variable
        for var in variables_to_fix:
            if var in test_data.columns:
                # Check if user provided a specific value
                if additional_global_vars and var in additional_global_vars:
                    global_stats[var] = additional_global_vars[var]
                    print(f"{var}: user specified = {global_stats[var]}")
                else:
                    # Auto-calculate mode for categorical, mean for continuous
                    if is_categorical(test_data[var]):
                        global_stats[var] = test_data[var].mode().iloc[0]
                        print(f"{var}: mode = {global_stats[var]}")
                    else:
                        global_stats[var] = test_data[var].mean()
                        print(f"{var}: mean = {global_stats[var]:.3f}")

        # Transfer covariates are not model x_vals, but the per-subject adjustment
        # reads them from each grid row, so they must be held at one stated value
        # (otherwise every grid row inherits test_data's first row's value).
        transfer_covariates = list(adjustment_covariates) if (use_transfer and adjustment_covariates) else []
        for var in transfer_covariates:
            if var in split_vars or var in global_stats:
                continue
            if var not in test_data.columns:
                raise ValueError(f"adjustment_covariates column '{var}' not found in test_data.")
            if additional_global_vars and var in additional_global_vars:
                global_stats[var] = additional_global_vars[var]
                print(f"{var} (transfer covariate): user specified = {global_stats[var]}")
            elif is_categorical(test_data[var]):
                global_stats[var] = test_data[var].mode().iloc[0]
                print(f"{var} (transfer covariate): mode = {global_stats[var]}")
            else:
                global_stats[var] = test_data[var].mean()
                print(f"{var} (transfer covariate): mean = {global_stats[var]:.3f}")

        def get_grid_data(test_data, fixed_values=None):
            x_col = list(x_axis.keys())[0]
            x_min, x_max = test_data[x_col].min(), test_data[x_col].max()
            x_grid = np.linspace(x_min, x_max, 200)
            
            # Initialize with a row from test_data to keep original values
            grid_data = pd.DataFrame([test_data.iloc[0].copy() for _ in range(len(x_grid))]).reset_index(drop=True)
            
            # Set x-axis values
            grid_data[x_col] = x_grid
            
            # Update fixed values (from variables_to_split)
            if fixed_values:
                for col, val in fixed_values.items():
                    grid_data[col] = val
            
            # Update ALL global stats (automatically calculated + user specified)
            for col, val in global_stats.items():
                grid_data[col] = val
            
            return grid_data

        def get_scatter_data(test_data, grid_data, combination=None):
            """
            Get the appropriate test data for scatter plotting based on plot_all_data and site_correction settings.
            """
            if plot_all_data:
                scatter_data = test_data.copy()
                
                if site_correction:
                    # Get reference site from grid_data
                    reference_site = grid_data[correction_col_name].iloc[0]
                    # Apply site correction
                    scatter_data = self.create_site_adjusted_data(scatter_data, reference_site, correction_col_name,
                                                                  model_train_data=train_data)
                    # Use the adjusted y values
                    scatter_data = scatter_data.copy()
                    scatter_data[self.y_val] = scatter_data[f'{self.y_val}_adjusted']
            else:
                # Filter test data based on subset_scatter and variables_to_split only
                scatter_data = test_data.copy()
                
                # Apply subset_scatter filtering (only specified variables from global_stats)
                if subset_scatter:
                    for var in subset_scatter:
                        if var in global_stats and var in scatter_data.columns:
                            scatter_data = scatter_data[scatter_data[var] == global_stats[var]]
                
                # Apply variables_to_split filtering for current combination
                if combination:
                    for col, val in combination.items():
                        scatter_data = scatter_data[scatter_data[col] == val]
            
            return scatter_data

        def plot_single(grid_data, test_data, train_data, title_suffix, combination=None, ax=None):
            x_col = list(x_axis.keys())[0]
            x_label = list(x_axis.values())[0]

            if use_transfer:
                from normgamlss.site_transfer_utils import centiles_transfer
                centile_values = centiles_transfer(
                    self, gam_refit_path, grid_data, train_data, centiles, func_name,
                    params_to_adjust=params_to_adjust,
                    adjustment_covariates=adjustment_covariates
                )
            else:
                centile_values = self.centiles(grid_data, train_data, centiles, func_name)


            from normgamlss.plot_style import (
                apply_publication_style, draw_centile_fan, qualitative_styles,
                save_figure, BLUE,
            )
            apply_publication_style()
            fan_color = centile_color or BLUE

            externally_provided_ax = ax is not None
            if externally_provided_ax:
                fig = ax.figure
            else:
                fig, ax = plt.subplots(figsize=figsize)
            legend_entries = draw_centile_fan(ax, grid_data[x_col].values, centile_values,
                                              centiles, color=fan_color)

            # Only plot scatter points if plot_scatter is True
            if plot_scatter:
                # Get appropriate scatter data
                scatter_data = get_scatter_data(test_data, grid_data, combination)

                if affected is not None:
                    # Filter affected array to match scatter_data indices
                    affected_indices = scatter_data.index
                    affected_filtered = affected[affected_indices]

                    # This layer should show only the unflagged/reference group --
                    # points with a flagged condition are drawn separately below,
                    # in their own color, so they shouldn't also sit underneath a
                    # layer labeled "Observed data" (every point on this plot IS
                    # observed data; what differs between groups is diagnostic
                    # status, not whether a point was actually observed).
                    affected_series = pd.Series(affected_filtered)
                    unaffected_row_mask = (affected_series.isna() | (affected_series == 'None')).to_numpy()
                    base_scatter_data = scatter_data[unaffected_row_mask]
                    base_label = 'Controls'
                else:
                    base_scatter_data = scatter_data
                    base_label = 'Observed data'

                ax.scatter(base_scatter_data[x_col], base_scatter_data[self.y_val], s=14, alpha=0.5,
                          color='black', linewidths=0, zorder=3, label=base_label)
                legend_entries.append((
                    Line2D([], [], marker='o', linestyle='', color='black', alpha=0.5,
                          markersize=5),
                    base_label
                ))

                if affected is not None:
                    unique_labels = pd.Series(affected_filtered).dropna().unique()
                    unique_labels = [lbl for lbl in unique_labels if lbl != 'None']
                    # Use the globally precomputed label->style map (built once
                    # from the FULL affected array before any plotting) so the
                    # same group keeps the same color/marker across every
                    # combination figure, even if a group is absent from some
                    # combinations' data slices.
                    colors = [global_affected_styles[lbl] for lbl in unique_labels]

                    for label, (color, marker) in zip(unique_labels, colors):
                        label_mask = affected_filtered == label
                        if label_mask.sum() > 0:
                            plot_x = scatter_data.loc[label_mask, x_col]
                            plot_y = scatter_data.loc[label_mask, self.y_val]
                            ax.scatter(plot_x, plot_y, color=color, marker=marker, s=14,
                                      alpha=0.6, linewidths=0, zorder=4, label=label)
                            legend_entries.append((
                                Line2D([], [], marker=marker, linestyle='', color=color,
                                      alpha=0.6, markersize=6),
                                label
                            ))

            # Set custom font sizes
            ax.set_xlabel(x_label, fontsize=font_size[1])
            ax.set_ylabel(self.y_val, fontsize=font_size[2])
            title_text = f'Centile Plot for {self.y_val} {title_suffix}'
            if use_transfer:
                title_text += ' (Transfer Adjusted)'
            ax.set_title(title_text, fontsize=font_size[0])
            handles = [h for h, _ in legend_entries]
            labels = [l for _, l in legend_entries]
            ax.legend(handles=handles, labels=labels, bbox_to_anchor=(1.02, 1),
                     loc='upper left', fontsize=font_size[3], frameon=False)
            fig.tight_layout()
            
            # Save the figure if save_image path is provided (only when we own
            # the figure -- if the caller passed ax=, they own display/saving
            # of the composite figure this Axes belongs to)
            if save_image is not None and not externally_provided_ax:
                # Generate filename with appropriate handling for multiple plots
                if file_name is None:
                    # Auto-generate a filename based on the plot content
                    plot_identifier = '_'.join([f"{k}_{v}" for k, v in combination.items()]) if combination else "all"
                    save_file_name = f'centiles_{self.y_val}_vs_{x_col}_{plot_identifier}.png'
                else:
                    # If user provided a filename and we have multiple plots, add an identifier
                    if combination:  # This means we're in a split scenario
                        # Extract the base name and extension
                        base_name, extension = os.path.splitext(file_name)
                        if not extension:  # If no extension was provided
                            extension = '.png'
                        # Add plot-specific identifier
                        plot_identifier = '_'.join([f"{k}_{v}" for k, v in combination.items()])
                        save_file_name = f"{base_name}_{plot_identifier}{extension}"
                    else:
                        save_file_name = file_name
                        # Ensure the file has an extension
                        if not any(save_file_name.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.pdf', '.svg']):
                            save_file_name += '.png'

                extra_formats = ['pdf'] if save_pdf else None
                saved_paths = save_figure(fig, save_image, save_file_name, dpi=dpi,
                                          extra_formats=extra_formats)
                for p in saved_paths:
                    print(f"Figure saved to {p}")
            
            if not externally_provided_ax:
                plt.show()

            print("\nValues used for centile calculation in this plot:")
            
            # Print variables_to_split values for this combination
            if combination:
                for var, val in combination.items():
                    print(f"{var}: {val}")

            # Print ALL fixed variables (from self.x_vals except x-axis and split variables)
            for var in list(self.x_vals) + transfer_covariates:
                if var != x_col and (not combination or var not in combination):
                    if var in global_stats:
                        print(f"{var}: {global_stats[var]}")
            
            # Print scatter filtering info if plot_all_data is False
            if not plot_all_data and plot_scatter:
                print(f"\nScatter data filtered by:")
                if subset_scatter:
                    print(f"  subset_scatter variables: {subset_scatter}")
                    for var in subset_scatter:
                        if var in global_stats:
                            print(f"    {var}: {global_stats[var]}")
                if combination:
                    print(f"  variables_to_split:")
                    for var, val in combination.items():
                        print(f"    {var}: {val}")
                if not subset_scatter and not combination:
                    print("  No filtering applied (showing all scatter data)")

            return fig, ax

        # Check if affected is provided and test_data lengths match
        if affected is not None:
            if len(test_data) != len(affected):
                raise ValueError("Length mismatch: 'affected' array length must match test_data length")
            affected = _controls_as_none(affected)   # 'healthy' labels -> Controls

        # Compute the affected-group color/marker assignment ONCE from the
        # full affected array, so every combination figure (when
        # variables_to_split is used) renders the same group with the same
        # color/marker, regardless of which groups appear in each slice.
        global_affected_styles = {}
        if affected is not None:
            from normgamlss.plot_style import qualitative_styles as _qstyles, BLUE as _BLUE
            _all_labels = pd.Series(affected).dropna().unique()
            _all_labels = [lbl for lbl in _all_labels if lbl != 'None']
            _styles = _qstyles(len(_all_labels), exclude=(centile_color or _BLUE))
            global_affected_styles = dict(zip(_all_labels, _styles))

        if variables_to_split is None:
            grid_data = get_grid_data(test_data)
            return plot_single(grid_data, test_data, train_data, "", None, ax=ax)
        else:
            combinations = [{}]
            for var, values in variables_to_split.items():
                combinations = [dict(comb, **{var: val}) for comb in combinations for val in values]

            # Resolve which combinations actually have data ONCE, and reuse
            # that same list below for plotting -- this is also how we know
            # up front whether ax= (which only works for a single plot) is
            # valid here, instead of discovering it partway through the loop.
            valid_combinations = []
            for combination in combinations:
                filtered_data = test_data.copy()
                for var, val in combination.items():
                    filtered_data = filtered_data[filtered_data[var] == val]
                if len(filtered_data) > 0:
                    valid_combinations.append((combination, filtered_data))
                else:
                    print(f"No data for combination: {combination}")

            if ax is not None and len(valid_combinations) != 1:
                raise ValueError(
                    f"ax= was provided, but variables_to_split resolves to "
                    f"{len(valid_combinations)} plot(s) with data here. ax= only "
                    f"works for a single plot -- either drop variables_to_split (or "
                    f"narrow it so only one combination has data), or drop ax= and "
                    f"let this function create its own figure(s)."
                )

            results = {}
            for combination, filtered_data in valid_combinations:
                title_parts = [f"{var}={val}" for var, val in combination.items()]
                grid_data = get_grid_data(filtered_data, fixed_values=combination)
                fig_ax = plot_single(grid_data, filtered_data, train_data,
                                     f"({', '.join(title_parts)})", combination, ax=ax)
                results[', '.join(title_parts)] = fig_ax

            if len(results) == 1:
                return next(iter(results.values()))
            return results

    def plot_continuous_centiles(self, test_data, train_data, centiles=[3, 10, 25, 50, 75, 90, 97], 
                    func_name=None, discrete_split=None, continuous_split=None, 
                    approximated=None, x_axis={'age': 'Age'}, y_axis=None, affected=None, 
                    additional_global_vars=None, figsize=None, save_image=None, file_name=None,
                    dpi=300, font_size=[16, 14, 14, 12],
                    centile_color=None, save_pdf=False):
        """
        Plot centiles against age with support for both discrete and continuous variable splitting. Draws the same shaded centile fan as plot_centiles, plus a soft feathered halo past the outermost centiles showing estimation uncertainty (95% CI).

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data
        - train_data (pandas.DataFrame): DataFrame containing the training data
        - centiles (list): List of centiles to plot (default is [3, 10, 25, 50, 75, 90, 97])
        - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
            older code keeps working (a different family raises an error); passing it shows a FutureWarning
            and it will be removed in the next version.
        - discrete_split (dict, optional): Dictionary with column name as key and list of values to split by
        - continuous_split (dict, optional): Dictionary with column name as key and tuple of (display_name, n_splits) as value
        - approximated (dict, optional): Dictionary of variables with their fixed values to use instead of mean/mode
        - x_axis (dict): Dictionary with column name as key and display name as value for x-axis
        - y_axis (str, optional): Name of y-axis variable (defaults to self.y_val)
        - affected (numpy.ndarray, optional): Array of binary values indicating affected status
        - additional_global_vars (list): List of column names to include in global stats calculation
        - figsize (tuple, optional): Figure size as (width, height) (default is calculated based on grid size)
        - save_image (str, optional): Folder path to save the image (default is None)
        - file_name (str, optional): File name for the saved image (default is None)
        - dpi (int): DPI for the saved image (default is 300)
        - font_size (list): Font sizes for [title, axes labels, subplot titles, legend] (default is [16, 14, 14, 12])
        - centile_color (str, optional): Hex color for the centile fan and its uncertainty halo.
            Defaults to a colorblind-safe blue.
        - save_pdf (bool): If True, additionally save a vector .pdf copy
            alongside the primary saved image (default is False).

        Returns:
        - (fig, axes): the matplotlib Figure and the 2D array of Axes used
          for the subplot grid, so you can keep customizing after this call
          (e.g. axes[0, 0].set_ylim(...), fig.savefig(...)).
        """
        func_name = self._func_name(func_name)

        if y_axis is None:
            y_axis = self.y_val

        def create_ranges(data, var_name, n_splits):
            min_val = data[var_name].min()
            max_val = data[var_name].max()
            ranges = np.linspace(min_val, max_val, n_splits + 1)
            return [(ranges[i], ranges[i+1]) for i in range(len(ranges)-1)]

        # First calculate or get the global values
        x_col = list(x_axis.keys())[0]
        train_columns = train_data.columns.tolist() if train_data is not None else [c for c in self.x_vals + [self.y_val] if c in test_data.columns]
        
        # Modified global stats calculation
        global_stats = {}
        if approximated:
            for col, val in approximated.items():
                global_stats[col] = val
                print(f"{col}: user provided = {global_stats[col]}")
                
        if additional_global_vars:
            for col in additional_global_vars:
                if col in train_columns and col != x_col and col != self.y_val:
                    if col not in global_stats:  # Skip if already in approximated
                        # mode, not mean, for a numeric code the model uses as a factor (e.g. integer site)
                        if pd.api.types.is_numeric_dtype(test_data[col]) and col not in self._model_factor_vars():
                            global_stats[col] = test_data[col].mean()
                            print(f"{col}: mean = {global_stats[col]}")
                        else:
                            global_stats[col] = test_data[col].mode().iloc[0]
                            print(f"{col}: mode = {global_stats[col]}")


        # Filter test_data based on global_stats before any other processing
        filtered_test_data = test_data.copy()
        for col, val in global_stats.items():
            filtered_test_data = filtered_test_data[filtered_test_data[col] == val]

        if affected is not None:
            # Accept a numpy array / list as documented, not only a Series: the
            # code below indexes it by test_data's row labels.
            if not isinstance(affected, pd.Series):
                affected = pd.Series(np.asarray(affected, dtype=object), index=test_data.index)
            print("Affected distribution after filtering:")
            affected = _controls_as_none(affected.fillna("None"))   # 'healthy' labels -> Controls
            print(np.unique(affected[filtered_test_data.index], return_counts=True))


        def get_grid_data(test_data, original_test_data, discrete_value=None, continuous_range=None):
            x_col = list(x_axis.keys())[0]
            
            # Store the original indices first
            original_indices = test_data.index
            
            x_min, x_max = test_data[x_col].min(), test_data[x_col].max()
            
            # Adaptive x-grid based on data distribution
            x_unique = np.sort(test_data[x_col].unique())
            x_gaps = np.diff(x_unique)
            median_gap = np.median(x_gaps)
            
            n_points = max(int((x_max - x_min) / median_gap), 50)  
            x_grid = np.linspace(x_min, x_max, min(n_points, 100))
            
            if continuous_range:
                var_name, (range_min, range_max) = continuous_range
                range_size = range_max - range_min
                
                if range_size < 1:
                    n_values = 3
                elif range_size < 10:
                    n_values = 5
                else:
                    n_values = max(7, min(int(range_size/5), 15))
                
                values = np.linspace(range_min, range_max, n_values)
                all_grid_data = []
                
                for val in values:
                    step = max(1, len(x_grid) // (n_values * 2))
                    reduced_x_grid = x_grid[::step]
                    
                    # Initialize with a row from test_data to keep original values
                    grid_data = pd.DataFrame([test_data.iloc[0].copy() for _ in range(len(reduced_x_grid))]).reset_index(drop=True)
                    
                    # Only update the columns we need to change
                    grid_data[x_col] = reduced_x_grid
                    if discrete_value is not None and discrete_split:
                        grid_data[list(discrete_split.keys())[0]] = discrete_value
                    grid_data[var_name] = val
                    for col, val in global_stats.items():
                        grid_data[col] = val
                    
                    all_grid_data.append(grid_data)
                
                grid_data = pd.concat(all_grid_data, ignore_index=True)
            else:
                # Initialize with a row from test_data to keep original values
                grid_data = pd.DataFrame([test_data.iloc[0].copy() for _ in range(len(x_grid))]).reset_index(drop=True)
                
                # Only update the columns we need to change
                grid_data[x_col] = x_grid
                if discrete_value is not None and discrete_split:
                    grid_data[list(discrete_split.keys())[0]] = discrete_value
                for col, val in global_stats.items():
                    grid_data[col] = val
            
            return grid_data[train_columns], original_indices

        # Now use filtered_test_data instead of test_data for all subsequent operations
        results = {}
        
        # Get discrete variable and its values
        if discrete_split:
            discrete_var, discrete_values = list(discrete_split.items())[0]
        else:
            discrete_var, discrete_values = None, [None]
                
        # Get continuous variable and number of splits
        if continuous_split:
            cont_var, (display_name, n_splits) = list(continuous_split.items())[0]
            ranges = create_ranges(filtered_test_data, cont_var, n_splits)
        else:
            cont_var, ranges = None, [None]
            display_name = None

        # Create plots for each combination
        for discrete_val in discrete_values:
            subset_data = filtered_test_data.copy()
            # print(f"subset data before {subset_data}")
            if discrete_val is not None:
                subset_data = subset_data[subset_data[discrete_var] == discrete_val]
                # print(f"subset data after {subset_data}")
                # print(f"\nFor {discrete_var}={discrete_val}:")
                key = f"{discrete_var}_{discrete_val}"
                    
            else:
                key = "all"

            
            # print(f"length o subset data: {subset_data.shape}")
            if len(subset_data) > 0:
                # print("Inside subset data > 0")
                results[key] = {}
                summed_range_data_len = 0
                # In the main function:
                for range_idx, range_tuple in enumerate(ranges):
                    if range_tuple:
                        range_min, range_max = range_tuple
                        # Half-open bins, except the last one also includes its
                        # upper edge - otherwise the subject(s) at the maximum
                        # value fall in no bin and disappear from the plot.
                        is_last_range = (range_idx == len(ranges) - 1)
                        range_data = subset_data[
                            (subset_data[cont_var] >= range_min) & 
                            ((subset_data[cont_var] <= range_max) if is_last_range
                             else (subset_data[cont_var] < range_max))
                        ]
                        
                        # print(f"\nDEBUG - Range {range_min:.2f} to {range_max:.2f}:")
                        # print(f"Range data indices: {range_data.index.tolist()[:5]}...")
                        # print(f"Number of points in range: {len(range_data)}")
                        
                        if affected is not None:
                            # print("Affected distribution in range data:")
                            range_affected = affected[range_data.index]
                            #print(np.unique(range_affected, return_counts=True))
                    else:
                        range_data = subset_data
                        range_affected = affected[range_data.index] if affected is not None else None

                    if len(range_data) > 0:
                        # print("Inside range data > 0")
                        grid_data, original_indices = get_grid_data(
                            range_data, 
                            filtered_test_data,
                            discrete_value=discrete_val,
                            continuous_range=(cont_var, (range_min, range_max)) if range_tuple else None
                        )
                        
                        # Calculate centiles using grid_data
                        # print("Before centiles")
                        # print(f"grid_data shape: {grid_data.shape}")
                        # print(f"train_data shape: {train_data.shape}")
                        # Checking if the columns of grid_data and train_data are the same and in same order

                        # Check if columns are exactly the same (including order)
                        columns_match = None if train_data is None else (grid_data.columns == train_data.columns).all()
                        # print("Grid data", grid_data.head())
                        # print("Train data", train_data.head())
                        # For more detailed comparison:
                        # print("Columns are identical and in same order:", columns_match)
                        ############################################################

                        centile_values = self.centiles(grid_data, train_data, centiles, func_name)
                        # print(f"After cetile values")
                        # Convert to numpy arrays for easier manipulation
                        x_values = grid_data[x_col].values
                        centile_values = np.array(centile_values)
                        
                        # Create bins for x values
                        n_bins = 50
                        x_bins = np.linspace(x_values.min(), x_values.max(), n_bins)
                        
                        # Initialize arrays for mean and std
                        mean_centiles = []
                        std_centiles = []
                        x_means = []
                        
                        # Group and calculate statistics
                        for i in range(len(x_bins)-1):
                            mask = (x_values >= x_bins[i]) & (x_values < x_bins[i+1])
                            if np.any(mask):
                                mean_centiles.append(np.mean(centile_values[mask], axis=0))
                                std_centiles.append(np.std(centile_values[mask], axis=0))
                                x_means.append(np.mean(x_values[mask]))
                        
                        # Convert to numpy arrays
                        mean_centiles = np.array(mean_centiles)
                        std_centiles = np.array(std_centiles)
                        x_means = np.array(x_means)
                        
                        # Store results
                        results[key][str(range_idx)] = {
                            'x_values': x_means.tolist(),
                            'centile_values': mean_centiles.tolist(),
                            'centile_std': std_centiles.tolist(),
                            'scatter_data': {
                                'x': range_data[x_col].values.tolist(),
                                'y': range_data[self.y_val].values.tolist(),
                                'indices': range_data.index.tolist()
                            }
                        }
                        # print("Inside results", results)
                        
                        if affected is not None:
                            # print("\nDEBUG - Storing affected data:")
                            # print(f"Original indices range: {min(original_indices)} to {max(original_indices)}")
                            range_affected = affected[original_indices]
                            non_none_mask = (range_affected != 'None')
                            # print(f"Number of non-None affected: {non_none_mask.sum()}")
                            
                            if non_none_mask.any():
                                results[key][str(range_idx)]['affected_data'] = {
                                    'x': range_data.loc[original_indices[non_none_mask], x_col].values.tolist(),
                                    'y': range_data.loc[original_indices[non_none_mask], self.y_val].values.tolist(),
                                    'affected': range_affected[non_none_mask].tolist(),
                                    'indices': original_indices[non_none_mask].tolist()
                                }
                                # print("Stored affected data distribution:")
                                #print(np.unique(range_affected[non_none_mask], return_counts=True))
                            
                        if range_tuple:
                            results[key][str(range_idx)]['range_info'] = {
                                'var_name': cont_var,
                                'min': range_min,
                                'max': range_max
                            }

        # Create plot
        n_rows = len(ranges)
        n_cols = len(discrete_values)

        from normgamlss.plot_style import (
            apply_publication_style, draw_centile_fan, qualitative_styles,
            save_figure, BLUE,
        )
        apply_publication_style()
        fan_color = centile_color or BLUE

        # Use custom figsize if provided, otherwise calculate based on grid size
        if figsize is None:
            figsize = (6*n_cols, 4*n_rows)
        fig = plt.figure(figsize=figsize)  

        # Create GridSpec for better control over spacing
        gs = fig.add_gridspec(n_rows, n_cols)
        axes = [[fig.add_subplot(gs[i, j]) for j in range(n_cols)] for i in range(n_rows)]
        axes = np.array(axes)
        
        fig.suptitle(f'Centile Plot for {y_axis}', fontsize=font_size[0])
        fig.text(0.04, 0.5, y_axis, va='center', rotation='vertical', fontsize=font_size[1])
        fig.text(0.5, 0.04, list(x_axis.values())[0], ha='center', fontsize=font_size[1])

        # Make axes 2D if needed
        if n_rows == 1 and n_cols == 1:
            axes = axes.reshape(1, 1)   # already 2-D; wrapping again gave a 4-D array
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)

        # Plot data
        first_affected_plotted = {}  # Keep track of which affected labels have been plotted
        fan_legend_entries = []      # Centile-fan legend entries (filled from the first subplot)

        # Compute one color/marker per affected label ONCE, from the full
        # label set, not per-subplot. Otherwise a label missing from one
        # subplot's data slice shifts the position-based color assignment
        # for that subplot only, and the same disorder can end up a
        # different color in different panels of the same figure.
        global_affected_colors = {}
        if affected is not None:
            all_unique_labels = pd.Series(affected).dropna().unique()
            all_unique_labels = sorted(lbl for lbl in all_unique_labels if lbl != 'None')
            global_styles = qualitative_styles(len(all_unique_labels), exclude=fan_color)
            global_affected_colors = dict(zip(all_unique_labels, global_styles))

        for col_idx, discrete_val in enumerate(discrete_values):
            # print(f"Discrete value: {discrete_val}")
            key = f"{discrete_var}_{discrete_val}" if discrete_val is not None else "all"
            
            # print(f"results: {results}")
            if key in results:
                # print(f"Key: {key}")
                for row_idx in range(n_rows):
                    if str(row_idx) in results[key]:
                        ax = axes[row_idx, col_idx]
                        data = results[key][str(row_idx)]
                        
                        # Plot centiles as a shaded fan -- identical visual
                        # language (and legend entries) to plot_centiles, so
                        # every centile plot in the package looks alike.
                        cv_arr = np.array(data['centile_values'])
                        std_arr = np.array(data['centile_std'])
                        fan_entries = draw_centile_fan(
                            ax, np.asarray(data['x_values']), cv_arr,
                            centiles, color=fan_color)
                        if row_idx == 0 and col_idx == 0:
                            fan_legend_entries = fan_entries
                        # This plot's extra information -- the estimation
                        # uncertainty of each centile (+/-1.96*SD across the
                        # continuous-split approximation) -- is drawn only
                        # where it is actually visible: as a soft feathered
                        # halo just past the outermost centiles. Interior
                        # centiles' uncertainty ribbons would sit underneath
                        # the fan's fills and only produce striping, so they
                        # are omitted rather than drawn invisibly.
                        z_score = 1.96  # for 95% confidence interval
                        lo_idx = int(np.argmin(centiles))
                        hi_idx = int(np.argmax(centiles))
                        ax.fill_between(data['x_values'],
                                    cv_arr[:, lo_idx] - z_score * std_arr[:, lo_idx],
                                    cv_arr[:, lo_idx],
                                    color=fan_color, alpha=0.07, linewidth=0, zorder=1.5)
                        ax.fill_between(data['x_values'],
                                    cv_arr[:, hi_idx],
                                    cv_arr[:, hi_idx] + z_score * std_arr[:, hi_idx],
                                    color=fan_color, alpha=0.07, linewidth=0, zorder=1.5)
                        
                        # Plot scatter points -- exclude any points that are
                        # flagged and drawn separately below in their own
                        # color, so this base layer is genuinely the
                        # unflagged/reference group when affected is
                        # provided (every point on this plot IS observed
                        # data; what differs between groups is diagnostic
                        # status, not whether a point was actually observed).
                        base_label = 'Controls' if affected is not None else 'Observed data'
                        base_x, base_y = data['scatter_data']['x'], data['scatter_data']['y']
                        if affected is not None and data.get('affected_data'):
                            flagged_indices = set(data['affected_data'].get('indices', []))
                            if flagged_indices:
                                keep_mask = [idx not in flagged_indices for idx in data['scatter_data']['indices']]
                                base_x = np.array(base_x)[keep_mask]
                                base_y = np.array(base_y)[keep_mask]

                        ax.scatter(base_x, base_y,
                                s=14, alpha=0.5, color='black', linewidths=0, zorder=3,
                                label=base_label if row_idx == 0 and col_idx == 0 else None)
                        
                        # Plot affected points if provided
                        if affected is not None and 'affected_data' in data:
                            affected_data = data.get('affected_data', {})
                            
                            if affected_data:
                                x_values = affected_data.get('x', [])
                                y_values = affected_data.get('y', [])
                                affected_values = affected_data.get('affected', [])
                                
                                unique_labels = np.unique([v for v in affected_values if v != 'None'])
                                
                                for label in unique_labels:
                                    # Only add label if we haven't plotted this affected type before
                                    should_label = label not in first_affected_plotted
                                    if should_label:
                                        first_affected_plotted[label] = True
                                    
                                    label_mask = np.array(affected_values) == label
                                    label_x = np.array(x_values)[label_mask]
                                    label_y = np.array(y_values)[label_mask]
                                    
                                    if len(label_x) > 0:
                                        color, marker = global_affected_colors[label]
                                        ax.scatter(label_x, label_y,
                                                color=color, marker=marker, s=14, alpha=0.6,
                                                linewidths=0, zorder=4,
                                                label=f'{label} Subjects' if should_label else None)
                        
                        # Add range information if applicable
                        if 'range_info' in data:
                            ax2 = ax.twinx()
                            ax2.set_ylabel(f"{display_name}: "
                                        f"[{data['range_info']['min']:.1f}-{data['range_info']['max']:.1f}]",
                                        rotation=270, labelpad=15)
                            ax2.set_yticks([])
                        
                        ax.set_xlabel('')
                        ax.set_ylabel('')
                        if row_idx == 0:
                            title = f'{discrete_var}={discrete_val}' if discrete_var else ''
                            ax.set_title(title, fontsize=font_size[2])

        # Gather all legend handles and labels from all subplots. The fan's
        # entries come first, as proxy handles returned by draw_centile_fan
        # (its bands/median carry no axes-level labels), followed by the
        # scatter-layer labels collected from the axes.
        all_handles = [h for h, _ in fan_legend_entries]
        all_labels = [l for _, l in fan_legend_entries]
        for row in range(n_rows):
            for col in range(n_cols):
                handles, labels = axes[row, col].get_legend_handles_labels()
                for h, l in zip(handles, labels):
                    if l not in all_labels:  # avoid duplicates
                        all_handles.append(h)
                        all_labels.append(l)

        # Create single legend with all items
        fig.legend(all_handles, all_labels, bbox_to_anchor=(0.98, 0.5), loc='center left',
                  fontsize=font_size[3], frameon=False)

        # Adjust layout
        plt.subplots_adjust(left=0.1, bottom=0.08, right=0.92, top=0.95)
        # Save the figure if save_image path is provided
        if save_image is not None:
            # Generate default file name if not provided
            if file_name is None:
                # Create identifier based on split variables
                discrete_part = f"_{discrete_var}" if discrete_var else ""
                continuous_part = f"_{cont_var}" if cont_var else ""
                file_name = f'continuous_centiles_{y_axis}{discrete_part}{continuous_part}.png'

            extra_formats = ['pdf'] if save_pdf else None
            saved_paths = save_figure(fig, save_image, file_name, dpi=dpi,
                                      extra_formats=extra_formats)
            for p in saved_paths:
                print(f"Figure saved to {p}")

        plt.show()

        return fig, axes


    def save_model(self, file_path):
        """
        Save the GAMLSS model to a file using R's saveRDS function.
        
        Parameters:
        - file_path (str): Path to save the model file.
        """
        # Ensure the file has .rds extension
        if not file_path.endswith('.rds'):
            file_path += '.rds'
        folder = os.path.dirname(file_path)
        if folder and not os.path.isdir(os.path.expanduser(folder)):   # R expands ~ too
            raise FileNotFoundError(f"Cannot save the model: folder '{folder}' does not exist.")

        r_code = f"""
        saveRDS({self.model_name}, file="{file_path}")
        """
        robjects.r(r_code)
        print(f"Model saved to {file_path}")


    def export_slim(self, train_data, file_path, grid_step=0.01):
        """
        Write a slim, data-free copy of this model to file_path (.rds), for sharing it
        or predicting without the training data. Run it once, with the data the model was
        fitted on; the file stores the coefficients, site effects and each smooth curve read
        off a grid of the continuous variable, and no row of the data. Load it with
        load_model() (it loads as '<model_name>_slim') and pass train_data=None.
        Diagnostics (residuals, fitted values, QQ/worm plots) need the full model.

        Parameters:
        - train_data (pd.DataFrame): the data the model was fitted on.
        - file_path (str): where to write the file (.rds is added if missing).
        - grid_step (float): spacing of the grid of the continuous variable (default 0.01).

        Returns:
        - dict: the self-check, for each parameter the largest difference between the
          rebuilt and the fitted linear predictor on the training rows.
        """
        from normgamlss import direct_predict as _direct
        return _direct.export_slim(self, train_data, file_path, grid_step=grid_step)

    @classmethod
    def load_model(cls, file_path):
        """
        Load a GAMLSS model from a file using R's readRDS function.
        
        Parameters:
        - file_path (str): Path to the saved model file.
        
        Returns:
        - Gamlss: A new Gamlss instance with the loaded model.
        """
        # Ensure the file has .rds extension
        if not file_path.endswith('.rds'):
            file_path += '.rds'
        if not os.path.isfile(os.path.expanduser(file_path)):   # R expands ~ too
            raise FileNotFoundError(f"Model file not found: '{file_path}'")

        from normgamlss import direct_predict as _direct
        _direct.ensure_r_code()
        # Load the model
        r_code = f"""
        loaded_model <- readRDS("{file_path}")
        model_call <- paste(deparse(loaded_model$call), collapse=" ")
        assign("temp_loaded_model", loaded_model)
        """
        robjects.r(r_code)
        if not robjects.r('inherits(temp_loaded_model, c("gamlss", "normgamlss_slim"))')[0]:
            robjects.r('rm(temp_loaded_model)')
            raise ValueError(f"'{file_path}' does not contain a GAMLSS model "
                             f"(a file written by save_model() or export_slim()).")

        # Extract model call
        model_call = robjects.r('model_call')[0]

        # Extract model name from the data parameter
        match = re.search(r'data\s*=\s*(\w+)_traindata', model_call)
        if match:
            model_name = match.group(1)
        else:
            model_name = "unknown_model"

        # Reassign the loaded model to the correct name in R. If a model of this session
        # already has that name, use a new one (name_2, name_3, ...): binding to it replaced
        # that model, and its Gamlss object then silently used the loaded one.
        if robjects.r(f'exists("{model_name}", envir = globalenv(), inherits = FALSE)')[0]:
            k = 2
            while robjects.r(f'exists("{model_name}_{k}", envir = globalenv(), inherits = FALSE)')[0]:
                k += 1
            model_name = f"{model_name}_{k}"
            if match:   # its training data goes by the new name; gamlss's summary() looks it up in the call
                robjects.r(f'temp_loaded_model$call$data <- as.name("{model_name}_traindata")')
        robjects.r(f'{model_name} <- temp_loaded_model')
        robjects.r('rm(temp_loaded_model)')

        # Extract y_val and x_vals from the formula. A family that keeps mu fixed
        # (e.g. PARETO1o) has no mu formula; the response is then read from the
        # call (a slim model stores its name).
        if robjects.r(f'is.null(tryCatch(formula({model_name}), error = function(e) NULL))')[0]:
            all_vars = robjects.r(f'if (inherits({model_name}, "normgamlss_slim")) {model_name}$response '
                                  f'else all.vars(eval({model_name}$call$formula)[[2]])')
        else:
            formula = stats.formula(robjects.r[model_name])
            all_vars = robjects.r(f"all.vars({formula})")
        y_val = str(all_vars[0])
        x_vals = [str(var) for var in all_vars[1:]]

        # Add predictors that appear only in the sigma, nu or tau formula.
        # Reading the mu formula alone dropped them, and prediction then
        # failed with "object '<name>' not found". (Some of these formulas
        # also carry the response, which is skipped.)
        for param in robjects.r(f"{model_name}$parameters"):
            if param == 'mu':
                continue
            # a parameter the family keeps fixed (e.g. nu and tau of NET, nu of LNO) has no formula
            for var in robjects.r(f'tryCatch(all.vars(formula({model_name}, what="{param}")), '
                                  f'error = function(e) character(0))'):
                if str(var) != y_val and str(var) not in x_vals:
                    x_vals.append(str(var))

        # Create a new Gamlss instance
        model = cls(model_name, x_vals, y_val)
        
        # Store the loaded R model object in the Gamlss instance
        model.r_model = robjects.r[model_name]
        model._claim_ownership()
        if _direct.is_slim(model_name):
            _direct.warn_if_gap(model_name)

        print(f"Model '{model_name}' loaded from {file_path}")

        return model

    ########## Used for plotting

    def _convert_to_numpy(self, r_obj):
        """Safely convert an R object or already-converted array to numpy."""
        try:
            return pandas2ri.rpy2py(r_obj)
        except NotImplementedError:
            return np.array(r_obj)
    
    def get_fitted_values(self):
        """
        Get the fitted mu values from the model.

        Returns:
        - numpy.ndarray: Fitted values for the mu parameter.
        """
        from normgamlss import direct_predict as _direct
        _direct.require_full_model(self, 'get_fitted_values')
        model = robjects.r[self.model_name]
        fitted_values = model.rx2('mu.fv')
        return self._convert_to_numpy(fitted_values)

    def get_residuals(self):
        """
        Get the model's (randomized quantile) residuals.

        Returns:
        - numpy.ndarray: Residuals as computed by R's GAMLSS.
        """
        from normgamlss import direct_predict as _direct
        _direct.require_full_model(self, 'get_residuals')
        model = robjects.r[self.model_name]
        residuals = model.rx2('residuals')
        return self._convert_to_numpy(residuals)
    
    def get_qq_data(self):
        """
        Compute theoretical vs. sample quantiles for a normal Q-Q plot of
        the model's residuals.

        Returns:
        - pandas.DataFrame: Columns 'theoretical_quantiles' and 'sample_quantiles'.
        """
        from normgamlss import direct_predict as _direct
        _direct.require_full_model(self, 'get_qq_data')
        model = robjects.r[self.model_name]
        residuals_py = self._convert_to_numpy(model.rx2('residuals'))
        n = len(residuals_py)
        theoretical_quantiles = norm.ppf(np.arange(1, n + 1) / (n + 1))
        sample_quantiles = np.sort(residuals_py)
        return pd.DataFrame({
            'theoretical_quantiles': theoretical_quantiles,
            'sample_quantiles': sample_quantiles
        })
    
    def get_density_data(self):
        """
        Estimate a kernel density (Silverman bandwidth) of the model's residuals.

        Returns:
        - density_df (pandas.DataFrame): Columns 'quantile_residuals' (100
            evenly-spaced evaluation points) and 'density' (estimated density
            at each point).
        - residuals (numpy.ndarray): The raw residuals the KDE was fit to.
        """
        from normgamlss import direct_predict as _direct
        _direct.require_full_model(self, 'get_density_data')
        model = robjects.r[self.model_name]
        residuals_py = self._convert_to_numpy(model.rx2('residuals'))
        kde = gaussian_kde(residuals_py, bw_method='silverman')
        quantile_residuals = np.linspace(min(residuals_py), max(residuals_py), 100)
        density = kde(quantile_residuals)
        return pd.DataFrame({
            'quantile_residuals': quantile_residuals,
            'density': density
        }), residuals_py
    
    # Diagnostic plot
    def gamlss_diagnostic_plot(self):
        """
        Generate R's built-in GAMLSS diagnostic plots (via base::plot on the
        fitted model) and display them inline in the notebook. Provides
        additional diagnostic information beyond plot_diagnostics()'s
        Python/matplotlib implementation, since it's rendered directly by
        R's own plotting code.

        Returns:
        - None
        """

        from normgamlss import direct_predict as _direct
        _direct.require_full_model(self, 'gamlss_diagnostic_plot')
        before = os.path.getmtime('plot.png') if os.path.isfile('plot.png') else None
        # Initialize an R graphics device
        grdevices.png(file="plot.png", width=600, height=400)
        # Plot the diagnostic plots 
        base.plot(robjects.r[self.model_name])

        # Close the graphics device
        grdevices.dev_off()
        if not os.path.isfile('plot.png') or os.path.getmtime('plot.png') == before:
            raise RuntimeError("R did not write 'plot.png': the png() graphics device of this R "
                               "installation is not working. plot_diagnostics() draws the same "
                               "panels with matplotlib.")

        # Display the generated plot in the notebook
        display(Image(filename='plot.png'))

    def plot_diagnostics(self, save_image=None, file_name=None, dpi=300, save_pdf=False, axs=None):
        """
        Plot the four standard GAMLSS diagnostic panels: residuals vs. fitted
        values, residuals vs. index, a residual density estimate, and a
        normal Q-Q plot.

        Parameters:
        - save_image (str, optional): Folder path to save the image (default is None)
        - file_name (str, optional): File name for the saved image (default is None)
        - dpi (int): DPI for the saved image (default is 300)
        - save_pdf (bool): If True, additionally save a vector .pdf copy
            alongside the primary saved image (default is False).
        - axs (2x2 array-like of matplotlib.axes.Axes, optional): Existing
            2x2 grid of Axes to draw the four panels into, for composing
            this into your own figure, e.g.
            fig, axs = plt.subplots(2, 2); model.plot_diagnostics(axs=axs).
            If provided, draws into it instead of creating its own figure,
            and skips plt.show()/save_image (you control display and
            saving). If None (default), behavior is unchanged from before.

        Returns:
        - (fig, axs): the matplotlib Figure and the 2x2 array of Axes used,
          so you can keep customizing after this call (e.g.
          axs[0, 0].set_ylim(...), fig.savefig(...)).
        """
        from normgamlss.plot_style import apply_publication_style, save_figure, BLUE, GREY
        apply_publication_style()

        fitted_values = self.get_fitted_values()
        residuals = self.get_residuals()   # now uses _convert_to_numpy internally
        qq_data = self.get_qq_data()
        density_data, residuals_py = self.get_density_data()
        plt.ion()
        externally_provided_axs = axs is not None
        if externally_provided_axs:
            fig = axs[0, 0].figure
        else:
            fig, axs = plt.subplots(2, 2, figsize=(10, 6))
        point_style = dict(s=16, alpha=0.55, color=BLUE, linewidths=0, zorder=3)

        # Plot against fitted values
        ax = axs[0, 0]
        ax.scatter(fitted_values, residuals, **point_style)
        ax.axhline(0, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1)
        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("Residuals")
        ax.set_title("Against Fitted Values")

        # Plot Against Index
        ax = axs[0, 1]
        ax.scatter(range(len(residuals)), residuals, **point_style)
        ax.axhline(0, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1)
        ax.set_xlabel("Index")
        ax.set_ylabel("Residuals")
        ax.set_title("Against Index")

        # Plot density estimate
        ax = axs[1, 0]
        ax.plot(density_data["quantile_residuals"], density_data["density"], color=BLUE, lw=1.6)
        ax.scatter(residuals_py, np.zeros_like(residuals_py), **point_style)
        ax.set_xlabel("Quantile Residuals")
        ax.set_ylabel("Density")
        ax.set_title("Density Estimate")

        # Plot Q-Q plot
        ax = axs[1, 1]
        ax.scatter(qq_data["theoretical_quantiles"], qq_data["sample_quantiles"], **point_style)
        ax.plot(qq_data["theoretical_quantiles"], qq_data["theoretical_quantiles"],
               color=GREY, linestyle='--', linewidth=1.1, zorder=2)
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")
        ax.set_title("Normal Q-Q Plot")

        if not externally_provided_axs:
            fig.suptitle("Diagnostic Plots", fontsize=16)
            fig.tight_layout()

        if save_image is not None and not externally_provided_axs:
            if file_name is None:
                file_name = f'diagnostics_{self.model_name}.png'
            extra_formats = ['pdf'] if save_pdf else None
            saved_paths = save_figure(fig, save_image, file_name, dpi=dpi,
                                      extra_formats=extra_formats)
            for p in saved_paths:
                print(f"Figure saved to {p}")

        if not externally_provided_axs:
            plt.show()
        print(base.plot(robjects.r[self.model_name])[0][0])

        return fig, axs




######### Permutation testing

def permutation_test(m_target_func, m_base_func, data, target_var, n_permutations=1000):
    """
    Simple sequential permutation test comparing a target and base model's
    AIC/BIC under random permutations of target_var.

    Note: this function is not called anywhere else in this package or in
    tutorial.ipynb. model_utils.run_models_with_permutation() /
    run_permutation_test_with_eval() are the versions actually used in the
    tutorial's Permutation Testing section -- they add multiprocessing,
    evaluation metrics, and seed management on top of the same core idea.
    This function is kept as-is rather than removed, in case it's used
    directly elsewhere outside this package's own docs/tutorial.

    Parameters:
    - m_target_func (callable): Function that fits and returns the target
        (more complex) Gamlss model given a DataFrame.
    - m_base_func (callable): Function that fits and returns the base
        (simpler) Gamlss model given a DataFrame.
    - data (pandas.DataFrame): Data to fit the real (unpermuted) models on,
        and to draw permutations from.
    - target_var (str): Column name to permute.
    - n_permutations (int): Number of permutations to run (default is 1000).

    Returns:
    - summary_df (pandas.DataFrame): AIC/BIC for both models, p-values
        (target row only), and convergence rate across permutations.
    - permutation_results (pandas.DataFrame): Per-permutation AIC/BIC/
        convergence for both models (one row per permutation).
    """
    # Create a DataFrame to store the permutation results
    permutation_results = pd.DataFrame(columns=['AIC_target', 'AIC_base', 'BIC_target', 'BIC_base',
                                                'Converged_target', 'Converged_base'])
    
    # Fit the original target model
    m_target = m_target_func(data)
    
    # Fit the original base model
    m_base = m_base_func(data)

    # Record the real fits' criteria NOW. The permuted fits below usually reuse
    # the same model_name, so they overwrite these R objects; reading AIC/BIC
    # after the loop (as before) returned the LAST PERMUTED fit's values.
    aic_target_real = stats.AIC(robjects.r[m_target.model_name])[0]
    aic_base_real = stats.AIC(robjects.r[m_base.model_name])[0]
    bic_target_real = stats.BIC(robjects.r[m_target.model_name])[0]
    bic_base_real = stats.BIC(robjects.r[m_base.model_name])[0]
    
    # Perform permutations
    for i in range(n_permutations):
        # Permute the target variable
        permuted_target = np.random.permutation(data[target_var])
        permuted_data = data.copy()
        permuted_data[target_var] = permuted_target
        
        # Fit the target model with permuted data
        m_target_permuted = m_target_func(permuted_data)
        
        # Fit the base model with permuted data
        m_base_permuted = m_base_func(permuted_data)
        
        # Store the permutation results
        permutation_results.loc[i] = [
            stats.AIC(robjects.r[m_target_permuted.model_name])[0],
            stats.AIC(robjects.r[m_base_permuted.model_name])[0],
            stats.BIC(robjects.r[m_target_permuted.model_name])[0],
            stats.BIC(robjects.r[m_base_permuted.model_name])[0],
            robjects.r[m_target_permuted.model_name].rx2('converged')[0],
            robjects.r[m_base_permuted.model_name].rx2('converged')[0]
        ]
    
    # Calculate the real differences in AIC and BIC (target - base: negative
    # means the target model is better)
    real_diff_aic = aic_target_real - aic_base_real
    real_diff_bic = bic_target_real - bic_base_real
    
    # Calculate the permutation differences in AIC and BIC
    permutation_diff_aic = permutation_results['AIC_target'] - permutation_results['AIC_base']
    permutation_diff_bic = permutation_results['BIC_target'] - permutation_results['BIC_base']
    
    # Calculate the p-values: In a non-parametric fashion. With diff = target -
    # base, "at least as good for the target" is a diff <= the real one (the
    # earlier >= gave p ~ 1 for a real effect). The real data count as one of the
    # arrangements (+1), so p is never 0 (Phipson and Smyth, 2010). No permutations
    # run: no p-value (NaN), as in model_utils.
    n_perm = len(permutation_diff_aic)
    p_value_aic = (1 + int(np.sum(permutation_diff_aic <= real_diff_aic))) / (1 + n_perm) if n_perm else np.nan
    p_value_bic = (1 + int(np.sum(permutation_diff_bic <= real_diff_bic))) / (1 + n_perm) if n_perm else np.nan
    
    # Calculate the convergence rates
    convergence_rate_target = np.mean(permutation_results['Converged_target'])
    convergence_rate_base = np.mean(permutation_results['Converged_base'])
    
    # Create a summary DataFrame
    summary_df = pd.DataFrame({
        'Model': ['Target', 'Base'],
        'AIC': [aic_target_real, aic_base_real],
        'BIC': [bic_target_real, bic_base_real],
        'P-value (AIC)': [p_value_aic, np.nan],
        'P-value (BIC)': [p_value_bic, np.nan],
        'Convergence Rate': [convergence_rate_target, convergence_rate_base]
    })
    
    return summary_df, permutation_results