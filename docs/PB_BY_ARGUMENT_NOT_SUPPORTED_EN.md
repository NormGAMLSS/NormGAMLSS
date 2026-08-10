# `pb()` does not support a `by=` argument

## 1. Purpose

This document records a finding related to (but distinct from) the
`pvc()` fixed-df prediction bug handled by the runtime patch in
`gamlss_python/gamlss_main.py` (see the "PVC fixed-structure prediction
patch" section there): formulas of the form

```r
pb(age, by = as.factor(sex))
```

do **not** fit a separate smooth curve per level of `sex`. `pb()` has no
`by` parameter. The `by = as.factor(sex)` argument is silently discarded --
no error, no warning -- and `pb()` fits **one shared smooth curve** across
all groups, exactly as if `by=` had never been written.

This is not a predict-time crash like the fixed-df `pvc()` issue. It is a
silent no-op at fit time. Any model, formula, or tutorial example using
`pb(x, by=...)` should be treated as fitting a pooled curve, not a
group-specific one, regardless of what a surrounding comment claims.

## 2. Evidence

Traced directly against the GAMLSS CRAN source
([`R/pb.R`](https://github.com/cran/gamlss/blob/master/R/pb.R)):

```r
pb <- function(x, df = NULL, lambda = NULL, max.df = NULL, control = pb.control(...), ...)

pb.control <- function(inter = 20, degree = 3, order = 2, start = 10, quantiles = FALSE,
                        method = c("ML", "GAIC", "GCV"), k = 2, ...)
```

- `pb()`'s formal parameters are `x`, `df`, `lambda`, `max.df`, `control`.
  There is no `by`.
- `pb()`'s own `...` is used for exactly one thing: building the default
  `control` argument via `pb.control(...)`. Any extra named argument
  (such as `by=`) that doesn't match one of `pb()`'s formals flows into
  that `...` and is forwarded to `pb.control()`.
- `pb.control()`'s formals are `inter`, `degree`, `order`, `start`,
  `quantiles`, `method`, `k`. Also no `by`.
- `pb.control()`'s own `...` is captured in its signature but **never
  referenced anywhere in its body** -- the function just builds and returns
  `list(inter=, degree=, order=, start=, quantiles=, method=, k=)`.

So the full path of `by = as.factor(sex)` through `pb(age, by = as.factor(sex))` is:

1. Doesn't match a named formal of `pb()` &rarr; falls into `pb()`'s `...`
2. That `...` is used only to build `control = pb.control(by = as.factor(sex))`
3. Doesn't match a named formal of `pb.control()` &rarr; falls into *its* `...`
4. `pb.control()`'s `...` is captured but never read &rarr; discarded

This was also confirmed by reading the full body of `gamlss.pb()` (the
function that actually does the fitting): it references `x`, `y`, `w`,
`xeval`, `lambda`, `df`, `control` -- never `by`, and there is no
factor-splitting logic anywhere in it.

By contrast, the official GAMLSS smoother documentation is explicit that
**`pvc()`** is the function designed for this: *"The `pvc()` fits a varying
coefficient model"* -- i.e. a smooth that varies by the levels of a factor.

## 3. Practical implication

Every formula of the shape `pb(x, by = <factor>)` -- wherever it appears,
tutorial or otherwise -- has been fitting one pooled smooth curve across
all groups, not a curve per group, with no error or warning raised at any
point. A comment claiming otherwise (e.g. *"by= means a separate smoothing
term for each sex"*) describes the intended behavior, not the actual one.

This does not affect the *rest* of the model (parametric terms, other
smoothers, random effects) -- only the specific `pb(..., by=...)` term
behaves as a plain `pb(...)` with `by` quietly dropped.

## 4. Recommended fix

Two options, depending on what was actually intended:

- **If group-specific smoothing was intended** (the common case, given the
  surrounding comments in these formulas): switch to `pvc(x, by=<factor>)`.
  Leaving `df=NULL` (the default) uses GAMLSS's automatic ML smoothing
  branch, which returns the per-level list structure the native prediction
  code already expects correctly. Even the fixed-df case
  (`pvc(x, by=..., df=<fixed>)`) now predicts correctly, since
  `predict_all()` installs a runtime compatibility patch automatically
  (see the "PVC fixed-structure prediction patch" section in
  `gamlss_python/gamlss_main.py`).
- **If a single pooled curve was actually intended**, simply drop `by=` and
  use `pvc(x)` -- with no `by=`, `pvc()` behaves identically to `pb()` (per
  the GAMLSS source itself), and this package uses `pvc()` exclusively for
  consistency. Correct any comment implying group-specific behavior.

## 5. Automated detection

Because this is a purely textual pattern in the formula string (no R
execution needed to detect it), `Gamlss.fit()` now scans the `r_code` string
for this pattern -- and for the fixed-df `pvc(by=, df=)` combination -- before
anything is sent to R, and raises a `UserWarning` naming the exact offending
call. See `check_formula_compatibility()` in `gamlss_main.py`. Both checks are warnings, not hard blocks:
neither prevents fitting, since a `pvc(by=, df=)` model can still be
predicted from successfully once the compatibility patch is applied, and a
`pb(by=...)` model is a valid (if likely unintended) model in its own right.

## 6. Relationship to the fixed-df `pvc()` predict-time bug

These are two different problems that are easy to conflate because both
involve `by=` and both silently fail to give you the group-specific
smoothing you asked for:

| | `pb(x, by=...)` | `pvc(x, by=..., df=<fixed>)` |
|---|---|---|
| Fails at | Fit time (silently) | Predict time (with an error) |
| Symptom | No error; fits a pooled curve | `$ operator is invalid for atomic vectors` |
| Root cause | `by=` isn't a `pb()`/`pb.control()` parameter at all | `regpenByFactor()`'s combined `fit$beta` vs. the native predict code's per-level-list assumption |
| Fix | Use `pvc()` instead | Apply the compatibility patch, or avoid `by=`+fixed `df=` together |
