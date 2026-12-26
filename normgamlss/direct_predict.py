"""
Predictions from a slim, data-free export of a fitted gamlss model, so that
prediction does not need the training data.

export_slim() is run once, right after fitting, while the training data is
still at hand. It stores for every parameter (mu, sigma, nu, tau):
  - the coefficients of the plain terms (intercept, factors, covariates),
  - each smoother read off a fixed grid of the continuous variable (one
    curve per group, e.g. per sex), or one value per group (e.g. site),
  - the link function, family, formulas and factor levels.
No row of the training data is stored, and groups with few training rows are
left out (min_group_size). A self-check rebuilds the linear
predictors of the training rows from the export and compares them with the
fitted model.
"""
import numbers
import warnings
import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

_R_CODE = r'''
.ngs_key <- function(groups, d) {
  if (!length(groups)) return(rep("all", nrow(d)))
  do.call(paste, c(lapply(groups, function(v) as.character(d[[v]])), sep = "|"))
}

.ngs_rx <- function(v) gsub(".", "\\.", v, fixed = TRUE)

.ngs_groups <- function(label, vars, d) {
  is_re <- grepl("^(re|random|ri)\\(", label)
  vars[vapply(vars, function(v) is_re || !is.numeric(d[[v]]) ||
                grepl(paste0("factor\\(\\s*", .ngs_rx(v), "\\s*\\)"), label), logical(1))]
}

# variables that appear only in a by= argument the smoother does not have: pb() and
# similar take by= into '...' and ignore it, so gamlss fits one curve for all groups
.ngs_ignored_vars <- function(e) {
  if (!is.call(e) || is.null(e$by)) return(character(0))
  fn <- tryCatch(match.fun(e[[1]]), error = function(err) NULL)
  if (is.null(fn) || "by" %in% names(formals(fn))) return(character(0))
  e2 <- e; e2$by <- NULL
  setdiff(all.vars(e$by), all.vars(e2))
}

.ngs_export_smooth <- function(label, s, d, step) {
  e <- str2lang(label)
  if (identical(e[[1]], as.name("re")) && !is.null(e$random)) {
    rhs <- e$random[[length(e$random)]]
    if (is.call(rhs) && identical(rhs[[1]], as.name("|")) && length(all.vars(rhs[[2]])))
      stop("term ", label, ": random slopes are not supported", call. = FALSE)
  }
  vars <- setdiff(intersect(all.vars(e), names(d)), .ngs_ignored_vars(e))
  if (!length(vars)) stop("term ", label, ": no data variables found")
  g <- .ngs_groups(label, vars, d); cont <- setdiff(vars, g)
  if (length(cont) > 1) stop("term ", label, ": more than one continuous variable is not supported")
  key <- .ngs_key(g, d); tol <- 1e-8 * max(1, max(abs(s)))
  if (!length(cont)) {
    parts <- split(s, key)
    spread <- max(vapply(parts, function(z) diff(range(z)), numeric(1)))
    if (spread > tol) stop("term ", label, ": not constant within groups (spread ", signif(spread, 3), ")")
    return(list(kind = "group", groups = g, values = vapply(parts, mean, numeric(1))))
  }
  # the curve lives on the smoother's own scale: its first argument, e.g. log(age) in pb(log(age))
  ex <- if (length(e) > 1 && !is.symbol(e[[2]]) && identical(all.vars(e[[2]]), cont)) e[[2]] else NULL
  xv <- if (is.null(ex)) NULL else tryCatch(eval(ex, d, globalenv()), error = function(err) NULL)
  if (!is.numeric(xv) || length(xv) != nrow(d)) ex <- NULL
  x <- if (is.null(ex)) as.numeric(d[[cont]]) else as.numeric(xv); curves <- list()
  if (!is.null(ex)) {   # same grid density as a step-sized grid on the raw variable
    r0 <- diff(range(d[[cont]])); if (r0 > 0) step <- signif(step * diff(range(x)) / r0, 1)
  }
  # one shared curve when the groups do not change it (e.g. pb() ignores by=)
  keys <- unique(key)
  if (length(keys) > 1) {
    i0 <- which(key == keys[1]); o <- order(x[i0]); x0 <- x[i0][o]; s0 <- s[i0][o]; u0 <- !duplicated(x0)
    f0 <- splinefun(x0[u0], s0[u0], method = "natural"); shared <- TRUE
    for (k in keys[-1]) {
      i1 <- which(key == k); inside <- x[i1] >= min(x0) & x[i1] <= max(x0)
      if (!any(inside) || max(abs(f0(x[i1][inside]) - s[i1][inside])) > 1e-6 * max(1, max(abs(s)))) { shared <- FALSE; break }
    }
    if (shared) { g <- character(0); key <- rep("all", nrow(d)) }
  }
  for (k in unique(key)) {
    i <- which(key == k); o <- order(x[i]); xs <- x[i][o]; ss <- s[i][o]
    first <- !duplicated(xs); grp <- cumsum(first)
    spread <- max(tapply(ss, grp, function(z) diff(range(z))))
    if (spread > tol) stop("term ", label, ": not a function of ", cont, " within groups (spread ", signif(spread, 3), ")")
    xu <- xs[first]; su <- as.vector(tapply(ss, grp, mean))
    lo <- floor(min(xu)); hi <- ceiling(max(xu))   # whole units: no exact data value stored
    grid <- lo + step * (0:round((hi - lo) / step))
    vals <- if (length(xu) == 1) rep(su, length(grid)) else splinefun(xu, su, method = "natural")(grid)
    curves[[k]] <- list(lo = lo, step = step, values = vals)
  }
  out <- list(kind = "curve", groups = g, var = cont, expr = ex, curves = curves)
  if (identical(e[[1]], as.name("lo"))) out$na_outside <- range(x)   # loess: NaN outside, as gamlss does
  out
}

.ngs_smooth_predict <- function(tm, nd, label) {
  key <- .ngs_key(tm$groups, nd)
  if (tm$kind == "group") {
    out <- unname(tm$values[key])
  } else {
    out <- rep(NA_real_, nrow(nd)); n_out <- 0
    x <- as.numeric(if (is.null(tm$expr)) nd[[tm$var]] else eval(tm$expr, nd, globalenv()))
    xname <- if (is.null(tm$expr)) tm$var else deparse1(tm$expr)
    for (k in unique(key)) {
      cv <- tm$curves[[k]]; if (is.null(cv)) next
      grid <- cv$lo + cv$step * (seq_along(cv$values) - 1); i <- key == k
      n_out <- n_out + sum(x[i] < min(grid) | x[i] > max(grid), na.rm = TRUE)
      out[i] <- splinefun(grid, cv$values, method = "natural")(x[i])
    }
    if (!is.null(tm$na_outside)) {
      off <- !is.na(x) & (x < tm$na_outside[1] | x > tm$na_outside[2])
      if (any(off)) { out[off] <- NA; warning(sum(off), " row(s) get NaN: ", xname, " outside the training range in term ",
                                               label, " (loess does not extrapolate)", call. = FALSE); n_out <- 0 }
    }
    if (n_out) warning(n_out, " value(s) of ", xname, " outside the training range in term ", label,
                       "; extrapolated linearly", call. = FALSE)
  }
  has_na <- Reduce(`|`, lapply(c(tm$groups, tm$var), function(v) is.na(nd[[v]])), rep(FALSE, nrow(nd)))
  miss <- is.na(out) & !has_na   # rows with missing inputs are reported once by .ngs_predict
  if (any(miss)) warning(sum(miss), " row(s) get NaN: no stored effect in term ", label, " for ",
                         paste(tm$groups, collapse = "/"), " = ", paste(unique(key[miss]), collapse = ", "),
                         if (is.null(tm$dropped)) " (not seen in training)" else
                           " (not seen in training, or left out of this slim model because the group is small)", call. = FALSE)
  out
}

.ngs_prepare <- function(slim, nd) {
  nd <- as.data.frame(nd)
  for (v in names(slim$levels)) if (v %in% names(nd)) {
    x <- factor(as.character(nd[[v]]), levels = slim$levels[[v]])
    bad <- !is.na(nd[[v]]) & is.na(x)
    if (any(bad)) stop("unseen level(s) of '", v, "': ", paste(unique(as.character(nd[[v]][bad])), collapse = ", "),
                       call. = FALSE)
    nd[[v]] <- x
  }
  nd
}

.ngs_eta <- function(slim, p, nd) {
  tm <- slim$terms[[p]]; beta <- tm$beta; b <- beta; b[is.na(b)] <- 0
  Xn <- matrix(0, nrow(nd), length(b), dimnames = list(NULL, names(b)))
  if ("(Intercept)" %in% names(b)) Xn[, "(Intercept)"] <- 1
  if (length(tm$lin)) {   # xlev: training levels, so factor() on one-level new data still works
    mm <- model.matrix(tm$lin_terms, model.frame(tm$lin_terms, nd, na.action = na.pass, xlev = tm$xlev))
    common <- intersect(colnames(mm), names(b)); Xn[, common] <- mm[, common, drop = FALSE]
  }
  for (sc in names(tm$lin_smooth)) Xn[, sc] <- as.numeric(eval(tm$lin_smooth[[sc]], nd, globalenv()))
  eta <- drop(Xn %*% b)
  for (sc in names(tm$smooths)) eta <- eta + .ngs_smooth_predict(tm$smooths[[sc]], nd, sc)
  for (oe in tm$offsets) eta <- eta + as.numeric(eval(oe, nd, globalenv()))
  eta
}

.ngs_export <- function(m, d, step = 0.01, model_name) {
  if (!inherits(m, "gamlss")) stop("not a fitted gamlss model")
  d <- as.data.frame(d)
  slim <- list(parameters = m$parameters, family = m$family,
               call = as.call(list(as.name("gamlss"), data = as.name(paste0(model_name, "_traindata")))),
               formulas = list(), levels = list(), terms = list(), check = list(), check_rel = list(), grid_step = step,
               normgamlss_slim = 1L)
  # model-level numbers only (no rows): AIC/BIC via logLik(), convergence flag
  ll <- logLik(m)
  slim$fit_stats <- list(logLik = as.numeric(ll), df = attr(ll, "df"), nobs = attr(ll, "nobs"))
  slim$converged <- m$converged; slim$iter <- m$iter
  slim$response <- all.vars(eval(m$call$formula)[[2]])   # name only; needed when mu has no formula (PARETO1o)
  for (p in m$parameters) {
    if (is.null(m[[paste0(p, ".terms")]])) {   # kept fixed by the family or by <p>.fix = TRUE: one constant
      fv <- m[[paste0(p, ".fv")]]
      if (diff(range(fv)) > 0) stop("parameter ", p, ": no formula but not constant", call. = FALSE)
      slim$fixed[[p]] <- fv[1]; next
    }
    f <- formula(m, what = p); environment(f) <- globalenv(); slim$formulas[[p]] <- f
    slim[[paste0(p, ".link")]] <- m[[paste0(p, ".link")]]
    X <- m[[paste0(p, ".x")]]; beta <- m[[paste0(p, ".coefficients")]]
    off <- m[[paste0(p, ".offset")]]
    trm <- m[[paste0(p, ".terms")]]   # offset(...) terms of the formula: kept as expressions, evaluated on new data
    offsets <- lapply(attr(trm, "offset"), function(i) attr(trm, "variables")[[i + 1]][[2]])
    if (length(off) && any(off != 0) && !length(offsets)) stop("parameter ", p, ": offsets are not supported")
    S <- m[[paste0(p, ".s")]]; smo <- if (is.null(S)) character(0) else colnames(S)
    labels <- attr(m[[paste0(p, ".terms")]], "term.labels"); lin <- setdiff(labels, smo)
    lin_smooth <- list()
    for (sc in intersect(smo, names(beta))) {   # the smoother's linear part: its first argument, e.g. age or log(age)
      if (is.na(beta[[sc]])) next
      ex <- str2lang(sc)[[2]]
      v <- tryCatch(as.numeric(eval(ex, d, globalenv())), error = function(err) NULL)
      if (is.null(v) || length(v) != nrow(X) || !isTRUE(max(abs(X[, sc] - v)) <= 1e-9 * max(1, abs(v))))
        stop("parameter ", p, ", term ", sc, ": cannot identify its linear column")
      lin_smooth[[sc]] <- ex
    }
    for (v in intersect(unique(unlist(lapply(lin, function(l) all.vars(str2lang(l))))), names(d)))
      if (!is.numeric(d[[v]]) || any(grepl(paste0("factor\\(\\s*", .ngs_rx(v), "\\s*\\)"), lin)))
        slim$levels[[v]] <- levels(as.factor(d[[v]]))
    smooths <- list()
    for (sc in smo) smooths[[sc]] <- .ngs_export_smooth(sc, S[, sc], d, step)
    lin_terms <- NULL; xlev <- NULL
    if (length(lin)) {   # terms with the training transformation baked in (attribute "predvars")
      has_int <- attr(m[[paste0(p, ".terms")]], "intercept") == 1
      mf <- model.frame(reformulate(lin, intercept = has_int), .ngs_prepare(slim, d), na.action = na.pass)
      lin_terms <- delete.response(terms(mf)); environment(lin_terms) <- globalenv()
      xlev <- .getXlevels(lin_terms, mf)
    }
    slim$terms[[p]] <- list(beta = beta, lin = lin, lin_terms = lin_terms, xlev = xlev, lin_smooth = lin_smooth,
                            smooths = smooths, offsets = offsets)
  }
  class(slim) <- "normgamlss_slim"
  dp <- .ngs_prepare(slim, d)
  for (p in names(slim$terms)) {
    tm <- slim$terms[[p]]
    if (length(tm$lin)) {
      mm <- model.matrix(tm$lin_terms, model.frame(tm$lin_terms, dp, na.action = na.pass, xlev = tm$xlev))
      covered <- c("(Intercept)", colnames(mm), names(tm$lin_smooth))
    } else covered <- c("(Intercept)", names(tm$lin_smooth))
    needed <- names(tm$beta)[!is.na(tm$beta)]
    if (length(setdiff(needed, covered)))
      stop("parameter ", p, ": unsupported term(s) ", paste(setdiff(needed, covered), collapse = ", "))
    lp <- m[[paste0(p, ".lp")]]
    slim$check[[p]] <- max(abs(.ngs_eta(slim, p, dp) - lp))
    slim$check_rel[[p]] <- slim$check[[p]] / max(1e-8, sd(lp), abs(mean(lp)))
  }
  slim
}

# Privacy step, run after the self-check: a stored value or curve of a group with only a few
# training rows is close to those people's own data (for a person-level random effect it IS
# personal), so groups with fewer than min_n rows are taken out together with their names.
# drop_all: take out every group of the random effects, whatever its size.
.ngs_drop_small <- function(slim, d, min_n, drop_all = FALSE) {
  info <- character(0); fixed <- character(0); dp <- .ngs_prepare(slim, d)
  for (p in names(slim$terms)) {
    for (sc in names(slim$terms[[p]]$smooths)) {
      tm <- slim$terms[[p]]$smooths[[sc]]
      if (!length(tm$groups)) next
      what <- if (tm$kind == "group") "values" else "curves"
      n <- table(.ngs_key(tm$groups, dp)); all_keys <- names(tm[[what]])
      is_random <- tm$kind == "group" && grepl("^(re|random|ri)\\(", sc)
      keep <- if (drop_all && is_random) character(0) else all_keys[as.vector(n[all_keys]) >= min_n]
      n_out <- length(all_keys) - length(keep); ref <- NULL
      if (n_out) {
        old <- tm[[what]]; tm[[what]] <- old[keep]; tm$dropped <- n_out
        if (tm$kind == "group") {   # the average group; from the kept groups only, so that no left-out value can be worked out
          ref <- "reference"; while (ref %in% all_keys) ref <- paste0(ref, "_group")
          tm[[what]][paste(rep(ref, length(tm$groups)), collapse = "|")] <- mean(if (length(keep)) old[keep] else old)
        }
        slim$terms[[p]]$smooths[[sc]] <- tm
      }
      g <- paste(tm$groups, collapse = "/")
      info <- c(info, paste0(p, ", ", sc, ": ", length(keep), " of ", length(all_keys), " groups of '", g, "' stored by name",
                             if (n_out) paste0("; ", n_out, if (drop_all && is_random) " left out" else paste0(" with fewer than ", min_n, " rows left out"),
                                               if (!is.null(ref)) paste0(" (use '", ref, "' for the average group)"))))
    }
  }
  for (v in names(slim$levels)) {   # plain factors: a level cannot be taken out of the coefficients
    n <- table(factor(as.character(d[[v]]), levels = slim$levels[[v]]))
    info <- c(info, paste0("plain factor '", v, "': ", length(n), " levels stored by name"))
    if (any(n < min_n)) fixed <- c(fixed, paste0("'", v, "' (", length(n), " levels, ", sum(n < min_n), " with fewer than ", min_n, " rows)"))
  }
  list(slim = slim, info = info, fixed = fixed)
}

.ngs_predict <- function(slim, newdata, type = "response") {
  nd <- .ngs_prepare(slim, newdata); res <- list()
  used <- intersect(unique(unlist(lapply(slim$formulas, function(f) all.vars(f[[length(f)]])))),
                    names(nd))
  n_na <- vapply(used, function(v) sum(is.na(nd[[v]])), numeric(1)); n_na <- n_na[n_na > 0]
  row_na <- Reduce(`|`, lapply(names(n_na), function(v) is.na(nd[[v]])), rep(FALSE, nrow(nd)))
  if (length(n_na)) warning(sum(row_na),
                            " row(s) have missing values (", paste0(names(n_na), ": ", n_na, collapse = ", "),
                            "); their predictions are NaN", call. = FALSE)
  for (p in slim$parameters) {
    if (!is.null(slim$fixed[[p]])) { res[[paste0(p, "_pred")]] <- rep(slim$fixed[[p]], nrow(nd)); next }   # as predictAll
    eta <- .ngs_eta(slim, p, nd)
    res[[paste0(p, "_pred")]] <- if (type == "link") eta else
      gamlss.dist::make.link.gamlss(slim[[paste0(p, ".link")]])$linkinv(eta)
  }
  for (p in names(res)) res[[p]][row_na] <- NA   # whole row, as predict_all() with training data
  as.data.frame(res)
}

# per-level random intercepts of the re() terms of one parameter, as create_site_adjusted_data()
# reads them from the lme fits of a full model (one grouping variable per term)
.ngs_re_effects <- function(slim, p) {
  out <- data.frame(offset = numeric(0), group = character(0))
  for (sc in names(slim$terms[[p]]$smooths)) {
    tm <- slim$terms[[p]]$smooths[[sc]]
    if (grepl("^re\\(", sc) && tm$kind == "group" && length(tm$groups) == 1)
      out <- rbind(out, data.frame(offset = unname(tm$values), group = names(tm$values)))
  }
  list(found = nrow(out) > 0, effects = out)
}

logLik.normgamlss_slim <- function(object, ...)
  structure(object$fit_stats$logLik, df = object$fit_stats$df, nobs = object$fit_stats$nobs, class = "logLik")
registerS3method("logLik", "normgamlss_slim", logLik.normgamlss_slim, envir = asNamespace("stats"))
formula.normgamlss_slim <- function(x, what = "mu", ...) x$formulas[[what]]
registerS3method("formula", "normgamlss_slim", formula.normgamlss_slim, envir = asNamespace("stats"))
print.normgamlss_slim <- function(x, ...) {
  cat("NormGAMLSS slim model (prediction only, no training data)\nfamily:", x$family[1],
      "| parameters:", paste(x$parameters, collapse = ", "), "\n"); invisible(x)
}
registerS3method("print", "normgamlss_slim", print.normgamlss_slim, envir = asNamespace("base"))
'''


def ensure_r_code():
    """Define the R helper functions once per R session."""
    if not robjects.r('exists(".ngs_predict")')[0]:
        robjects.r('suppressWarnings(suppressMessages(library(gamlss.dist)))')
        robjects.r(_R_CODE)


def is_slim(model_name):
    """True if the R object called model_name is a slim export."""
    ensure_r_code()
    return bool(robjects.r(
        f'exists("{model_name}") && inherits({model_name}, "normgamlss_slim")')[0])


def export_slim(model, train_data, file_path, grid_step=0.01, min_group_size=10):
    """
    Write a slim, data-free copy of a fitted model to file_path (.rds).
    Groups (e.g. sites) with fewer than min_group_size training rows are left out;
    "all" leaves out every group of the random effects.
    Returns the self-check: for each parameter, the largest difference
    between the rebuilt and the fitted linear predictor on the training rows.
    """
    drop_all = isinstance(min_group_size, str) and min_group_size == "all"
    if not drop_all and (isinstance(min_group_size, (bool, str)) or not isinstance(min_group_size, numbers.Integral)
                         or min_group_size < 1):
        raise ValueError(f"min_group_size must be a whole number of at least 1, or 'all'; got {min_group_size!r}.")
    min_n = 10 if drop_all else int(min_group_size)
    ensure_r_code()
    if not file_path.endswith('.rds'):
        file_path += '.rds'
    data_name = f"{model.model_name}_exportdata"
    cols = [c for c in model.x_vals + [model.y_val] if c in train_data.columns]
    with localconverter(robjects.default_converter + pandas2ri.converter):
        robjects.globalenv[data_name] = robjects.conversion.py2rpy(train_data.loc[:, cols])
    try:
        robjects.r(f'.ngs_tmp_slim <- .ngs_export({model.model_name}, {data_name}, '
                   f'step = {grid_step}, model_name = "{model.model_name}_slim")')   # loads as <name>_slim
        robjects.r(f'.ngs_tmp_drop <- .ngs_drop_small(.ngs_tmp_slim, {data_name}, {min_n}, '
                   f'{"TRUE" if drop_all else "FALSE"}); .ngs_tmp_slim <- .ngs_tmp_drop$slim')
        robjects.r(f'saveRDS(.ngs_tmp_slim, file = "{file_path}")')
        for line in robjects.r('.ngs_tmp_drop$info'):
            print(f"Slim model | {line}")
        fixed = list(robjects.r('.ngs_tmp_drop$fixed'))
        if fixed:
            warnings.warn(
                "The slim model keeps the level names and coefficients of the plain factor(s) " + ", ".join(fixed) +
                ": min_group_size works on random effects and smoothers only. A coefficient of a level with few "
                "people is close to their own data; use a random effect, e.g. re(random=~1|as.factor(site)), if "
                "this model will be shared.", UserWarning, stacklevel=3)
        check = dict(zip(robjects.r('names(.ngs_tmp_slim$check)'),
                         robjects.r('unlist(.ngs_tmp_slim$check)')))
        rel = dict(zip(robjects.r('names(.ngs_tmp_slim$check_rel)'),
                       robjects.r('unlist(.ngs_tmp_slim$check_rel)')))
        bad = {p: v for p, v in rel.items() if v > 1e-6}
        if bad:
            warnings.warn(
                "The fitted gamlss model is not fully self-consistent: its stored terms differ "
                "from its own fitted linear predictor (relative gap " +
                ", ".join(f"{p} {v:.1e}" for p, v in bad.items()) + "). Predictions from the "
                "slim model and from predict_all() with training data both carry this gap; "
                "check that the model converged.", UserWarning, stacklevel=3)
    finally:
        robjects.r(f'rm(list = intersect(c("{data_name}", ".ngs_tmp_slim", ".ngs_tmp_drop"), ls(all.names = TRUE)))')
    return check


def warn_if_gap(model_name):
    """On loading a slim model: warn once if the fitted model it came from had the gamlss parts gap."""
    rel = dict(zip(robjects.r(f'names({model_name}$check_rel)'), robjects.r(f'unlist({model_name}$check_rel)')))
    bad = {p: v for p, v in rel.items() if v > 1e-6}
    if bad:
        warnings.warn(
            "This slim model was exported from a gamlss fit whose stored terms do not add up to its "
            "own fitted linear predictor (relative gap " + ", ".join(f"{p} {v:.1e}" for p, v in bad.items()) +
            "). The slim model predicts from the stored terms; predict_all() with the training data "
            "shows the same gap as gamlss's 'discrepancy' warning, so the two routes can differ slightly.",
            UserWarning, stacklevel=3)


def require_full_model(model, what):
    """Clear error for functions that need the training rows a slim model does not keep."""
    if is_slim(model.model_name):
        raise ValueError(
            f"{what}() needs the full gamlss model: a slim model keeps no training rows, so it has no "
            "fitted values or residuals of its own. Load the full model saved by save_model() for "
            "diagnostics; for new data with outcomes, z_score() gives the out-of-sample residuals.")


def re_effects(model, param):
    """Per-level re() effects of one parameter of a slim model (for create_site_adjusted_data)."""
    return robjects.r(f'.ngs_re_effects({model.model_name}, "{param}")')


def slim_predict_all(model, test_data, transform=True, verbose=False):
    """Predict all parameters from a slim model; same output as predict_all()."""
    if not is_slim(model.model_name):
        raise ValueError(
            "train_data is required for a full gamlss model. To predict without "
            "it, load a slim model written by export_slim().")
    nd = f"{model.model_name}_newdata"
    type_val = "response" if transform else "link"
    with localconverter(robjects.default_converter + pandas2ri.converter):
        robjects.globalenv[nd] = robjects.conversion.py2rpy(test_data.loc[:, model.x_vals])
        try:
            pred = robjects.r(f'.ngs_predict({model.model_name}, {nd}, type = "{type_val}")')
        finally:
            robjects.r(f'rm({nd})')
    if verbose:
        print("Model summary:")
        for line in robjects.r(f"capture.output(print({model.model_name}))"):
            print(line)
        print("\nLink functions:")
        for p in robjects.r(f"{model.model_name}$parameters"):
            link = robjects.r(f'if (is.null({model.model_name}${p}.link)) "fixed" else {model.model_name}${p}.link')[0]
            print(f"{p}_link: {link}")
        print("\nTransformations applied:" if transform else "\nNo transformations applied.")
    return pred
