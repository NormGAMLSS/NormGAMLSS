import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
import numpy as np
import pandas as pd
import logging
import sys
import shutil
import os
import pickle
from tqdm import tqdm
import warnings
import re
import functools

from rpy2.rinterface_lib.callbacks import logger as rpy2_logger

rpy2_logger.setLevel(logging.ERROR)   # suppress noisy R output during loading
gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')
rpy2_logger.setLevel(logging.WARNING)  # restore to Python's default

# Import from other modules (adjust path as needed)
from normgamlss.gamlss_main import Gamlss, _is_healthy_label, _check_unclear_healthy_labels, _ensure_safe_dist, _warn_missing_rows, _match_affected



# ============================================================================
# Helper Functions
# ============================================================================

def _resolve_n_samples(data, sample_size):
    """
    Resolve sample_size to an integer count.
    - 0 < sample_size < 1  → treated as a fraction of len(data)
    - sample_size >= 1     → treated as an absolute number of samples
    """
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if 0 < sample_size < 1:
        # FIX (T10): the fraction branch had no floor. int(40 * 0.01) == 0, and the
        # samplers then failed downstream with an unhelpful ZeroDivisionError or
        # returned an empty frame. Fail here, where the cause is visible.
        n = int(len(data) * sample_size)
        if n < 1:
            raise ValueError(
                f"sample_size={sample_size} of {len(data)} rows resolves to {n} "
                f"samples. Increase sample_size or pass an absolute count."
            )
        return n
    if isinstance(sample_size, float) and not sample_size.is_integer():
        raise ValueError("sample_size >= 1 must be an integer (or int-valued float).")
    n = int(sample_size)
    if n > len(data):
        raise ValueError(f"sample_size ({n}) exceeds available data ({len(data)}).")
    return n

def _filter_healthy_subjects(data, affected=None, affected_col_name='affected',
                             treat_missing_as_healthy=False):
    """
    Filter data to include only healthy subjects based on various affected status formats.

    Supports:
    - Binary masking: 0 (healthy), 1 (affected)
    - Healthy labels: the whole string is one of HEALTHY_LABELS in gamlss_main,
      any case ('healthy', 'healthy control(s)', 'control(s)'). Other labels that
      mention 'healthy' or 'control' (e.g. 'healthy subject', 'unhealthy') raise
      a ValueError asking to rename them

    'None' sentinel vs. genuinely missing status
    ----------------------------------------------
    These are two different things, previously conflated:
      - The literal STRING 'None' is this library's documented sentinel meaning
        "this subject is healthy" (e.g. `df[df['affected']=='None']`). It is
        always treated as healthy - unconditionally, unchanged from the original
        behavior. It is a valid value, not missing data.
      - NaN (a genuinely missing entry) is UNKNOWN status, not healthy status.
        Including it silently contaminates the calibration sample used to
        estimate the site adjustment, so it is rejected unless
        treat_missing_as_healthy=True.

    Parameters:
    - data (pandas.DataFrame): The data to filter
    - affected (array-like, optional): Array indicating affected status. If None, tries to find column in data.
    - affected_col_name (str): Name of the column to look for if affected is None (default is 'affected')
    - treat_missing_as_healthy (bool): If True, rows with genuinely missing (NaN)
        status are counted as healthy. Default False, which raises instead. Has no
        effect on the literal string 'None', which is always treated as healthy.

    Returns:
    - pandas.DataFrame: Filtered data containing only healthy subjects
    """
    # If no affected array provided, try to find it in the dataframe
    if affected is None:
        if affected_col_name in data.columns:
            print(f"No 'affected' array provided. Using '{affected_col_name}' column from data.")
            affected = data[affected_col_name].values
        else:
            # FIX (T08): a print cannot be filtered, escalated, or recovered from a
            # cleared notebook. Every patient becomes calibration-eligible here, so
            # this needs to be a real warning.
            warnings.warn(
                f"No 'affected' array provided and no '{affected_col_name}' column "
                f"found. Treating all {len(data)} subjects as healthy - patients may "
                f"enter the calibration sample.",
                RuntimeWarning, stacklevel=2
            )
            return data.copy()
    
    if len(affected) != len(data):
        raise ValueError(f"Length mismatch: 'affected' array length ({len(affected)}) must match data length ({len(data)})")
    affected = _match_affected(affected, data)
    
    # Convert to pandas Series for easier handling
    affected_series = pd.Series(affected, index=data.index)
    
    # Initialize healthy mask as all False
    healthy_mask = pd.Series(False, index=data.index)
    
    # Case 1a: the literal string 'None' - this library's documented healthy
    # sentinel (see e.g. the tutorial's df[df['affected']=='None'] convention).
    # This is a valid, intentional value, not missing data. Always healthy.
    explicit_none_mask = (affected_series == 'None')

    # Case 1b: genuinely missing status (NaN). Unknown status is not healthy
    # status - contaminates the calibration sample if silently included, so it
    # is rejected by default rather than assumed. FIX (T08) target: this half
    # only. The 'None' sentinel above was incorrectly swept into the same gate
    # in an earlier version of this fix and has been split back out.
    missing_mask = affected_series.isna()
    n_missing = int(missing_mask.sum())
    if n_missing and not treat_missing_as_healthy:
        raise ValueError(
            f"{n_missing} of {len(data)} subjects have missing (NaN) affected "
            f"status. Missing status is not healthy status. Pass "
            f"treat_missing_as_healthy=True to include them as controls. (The "
            f"literal string 'None' is unaffected by this check - it is always "
            f"treated as healthy.)"
        )

    # Case 2: Binary masking - 0 is healthy, 1 (or any non-zero) is affected
    # Check if the data is numeric and contains only 0s and 1s
    if pd.api.types.is_numeric_dtype(affected_series):
        unique_vals = affected_series.dropna().unique()
        # If binary (0 and 1), treat 0 as healthy
        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            binary_mask = (affected_series == 0) | (affected_series == 0.0)
            healthy_mask = healthy_mask | binary_mask
        else:
            # FIX (T09): non-binary numeric codes (e.g. diagnosis 0/1/2) skipped both
            # this branch and the string branch, leaving an all-False mask and a
            # downstream "No healthy subjects" error that named nothing useful.
            raise ValueError(
                f"Numeric 'affected' must be binary (0 = healthy, 1 = affected). "
                f"Observed values: {sorted(unique_vals.tolist())}. Recode before "
                f"calling, or pass a string/boolean status column instead."
            )
    
    # Case 3: String labels - the whole label must be one of HEALTHY_LABELS;
    # labels that only look like one (e.g. 'healthy subject') raise an error
    if affected_series.dtype == object or pd.api.types.is_string_dtype(affected_series):
        _check_unclear_healthy_labels(affected_series)
        string_mask = affected_series.notna()
        for idx in affected_series[string_mask].index:
            if _is_healthy_label(affected_series[idx]):
                healthy_mask[idx] = True
    
    # Combine all masks
    healthy_mask = healthy_mask | explicit_none_mask   # always - documented sentinel
    if treat_missing_as_healthy:
        healthy_mask = healthy_mask | missing_mask     # opt-in - genuine NaN only
    
    filtered_data = data[healthy_mask].copy()
    n_healthy = len(filtered_data)
    n_total = len(data)
    
    print(f"Using {n_healthy} healthy subjects out of {n_total} total subjects")
    
    if n_healthy == 0:
        raise ValueError("No healthy subjects found in the data after filtering")
    
    return filtered_data


def find_link(model_name, param):
    """Get link functions for each parameter."""
    link = robjects.r[model_name].rx2(f'{param}.link')
    # a parameter the family keeps fixed (e.g. nu, tau of NET) has no link:
    # gamlss returns its value unchanged on both the link and response scale
    return link[0] if link is not robjects.NULL and len(link) else "identity"


def _modeled_params(model_name):
    """Parameters with a formula; the family may keep others fixed (e.g. nu, tau of NET)."""
    return list(robjects.r(f'''Filter(function(p) !is.null(tryCatch(formula({model_name}, what = p),
                                                                       error = function(e) NULL)),
                                        {model_name}$parameters)'''))


def _gamlss_link(value, link, inverse=False):
    """Any other gamlss link (e.g. logshiftto2 of TF2 nu, SST tau), computed by gamlss itself."""
    fn = "linkinv" if inverse else "linkfun"
    v = np.asarray(value, dtype=float)
    return np.array(robjects.r(f'gamlss.dist::make.link.gamlss("{link}")${fn}')(robjects.FloatVector(v.ravel()))).reshape(v.shape)


def create_offset_term(param, link, suffix="_pred"):
    """Create offset term based on link function."""
    param = param + suffix
    if link == "identity":
        return f"offset({param})"
    elif link == "log":
        return f"offset(log({param}))"
    elif link == "logit":
        return f"offset(log({param} / (1 - {param})))"
    elif link == "inverse":
        return f"offset(1 / {param})"
    elif link == "sqrt":
        return f"offset(sqrt({param}))"
    else:
        # gamlss's own link function; a helper name, because Gamlss.fit() splits
        # the model code on the text "gamlss(" (make.link.gamlss( would cut it)
        robjects.r('.normgamlss_linkfun <- function(x, link) gamlss.dist::make.link.gamlss(link)$linkfun(x)')
        return f'offset(.normgamlss_linkfun({param}, "{link}"))'


def apply_link(value, link):
    """Apply the link function (response scale -> linear-predictor scale)."""
    if link == "identity":
        return value
    elif link == "log":
        return np.log(value)
    elif link == "logit":
        return np.log(value / (1 - value))
    elif link == "inverse":
        return 1 / value
    elif link == "sqrt":
        return np.sqrt(value)
    else:
        return _gamlss_link(value, link)


def get_coef(model_name, param):
    """Get coefficient from model parameter."""
    return robjects.r[model_name].rx2(f'{param}.coefficients')[0]


def _adjusted_params_in_refit(gam_refit_name):
    """
    Return the parameters that site_transfer() actually adjusted in this
    refit model, read from the model itself.

    A parameter was adjusted when its refit formula contains the offset of the
    main model's prediction AND has an estimated intercept. The other two
    shapes site_transfer() writes are not adjustments:
      - left out of params_to_adjust: no formula given, so gamlss fits a free
        constant (~1, no offset) on the calibration subjects;
      - pinned (pin_unadjusted_params=True): ~ -1 + offset(...), no coefficient.
    Treating either as an adjustment applies a meaningless value (a free
    constant is the calibration sample's own level, not a shift).
    """
    flags = robjects.r(f"""
        sapply({gam_refit_name}$parameters, function(p) {{
            fo <- tryCatch(formula({gam_refit_name}, what = p), error = function(e) NULL)   # fixed: none
            if (is.null(fo)) return(FALSE)
            f <- paste(deparse(fo), collapse = " ")
            grepl("offset(", f, fixed = TRUE) && length(coef({gam_refit_name}, what = p)) > 0
        }})
    """)
    params = list(robjects.r(f"{gam_refit_name}$parameters"))
    return [p for p, f in zip(params, flags) if bool(f)]


def _resolve_params_to_adjust(gam_refit_name, params_to_adjust):
    """
    None -> the parameters the refit model actually adjusted. An explicit list
    is checked against the same set, so a parameter that was refit as a free
    constant (or pinned) is never applied as if it were an adjustment.
    """
    adjusted = _adjusted_params_in_refit(gam_refit_name)
    if params_to_adjust is None:
        return adjusted
    not_adjusted = [p for p in params_to_adjust if p not in adjusted]
    if not_adjusted:
        raise ValueError(
            f"params_to_adjust={list(params_to_adjust)} includes {not_adjusted}, "
            f"which the adjustment model '{gam_refit_name}' did not adjust (they "
            f"were refit as free constants or pinned). Parameters it adjusted: "
            f"{adjusted}. Pass the same params_to_adjust used in site_transfer, "
            f"or leave it as None to read it from the model."
        )
    return list(params_to_adjust)


def adjust_predictions(predictions, gam_refit_name, params_to_adjust=None):
    """
    Adjust predictions using a GAM refit model already loaded in R environment.
    
    The adjustment method depends on the link function used for each parameter:
    - Identity: additive           mu_adj = mu_pred + b0
    - Log:      multiplicative     mu_adj = mu_pred * exp(b0)
    - Logit:    on the logit scale mu_adj = plogis(logit(mu_pred) + b0)
    - Inverse:  on the 1/mu scale  mu_adj = mu_pred / (1 + b0 * mu_pred)
    - Sqrt:     on the sqrt scale  mu_adj = (sqrt(mu_pred) + b0)^2

    Each is the inverse of the offset term built by create_offset_term() for the
    same link, so the adjustment undoes exactly what the refit fitted.
    
    Parameters:
    - predictions (pandas.DataFrame): DataFrame with original predictions on response scale
    - gam_refit_name (str): Name of the GAM refit model in R environment
    - params_to_adjust (list, optional): List of parameters to adjust.
        If None, adjusts the parameters the refit model actually adjusted
        (read from the model, see _adjusted_params_in_refit). An explicit list
        must be a subset of those.
    
    Returns:
    - pandas.DataFrame: Adjusted predictions on response scale
    
    Note: Input predictions must be on response/natural scale (from predict_all with transform=True)
          Output predictions remain on response/natural scale
    """
    adjusted_predictions = predictions.copy()
    available_params = robjects.r(f"{gam_refit_name}$parameters")
    param_names = list(available_params)
    
    # None -> the parameters the refit actually adjusted. It used to mean "every
    # parameter in the refit", which applied a free-constant (params_to_adjust
    # subset) refit's raw sigma/nu/tau as if it were an adjustment, and crashed
    # on pinned parameters (they have no coefficient).
    params_to_adjust = _resolve_params_to_adjust(gam_refit_name, params_to_adjust)

    for param in params_to_adjust:
        if param not in param_names:
            print(f"Warning: {param} not in model parameters, skipping")
            continue

        link = find_link(gam_refit_name, param)

        # A refit fitted with adjustment_covariates has covariate coefficients
        # next to the intercept. Using the intercept alone gives every subject
        # the reference level's adjustment, silently - refuse instead.
        _coef_names = list(robjects.r(f'names(coef({gam_refit_name}, what="{param}"))'))
        _extra = [c for c in _coef_names if c != '(Intercept)']
        if _extra:
            raise ValueError(
                f"The adjustment model '{gam_refit_name}' was fitted with covariate "
                f"terms for '{param}' ({_extra}). Pass the same adjustment_covariates "
                f"used in site_transfer (per-subject adjustment); the scalar intercept "
                f"alone would give every subject the reference level's adjustment."
            )
        intercept = get_coef(gam_refit_name, param)
        
        # Get the predicted values (on response scale)
        pred_values = adjusted_predictions[f'{param}_pred'].values
        
        if link == "identity":
            # Identity: μ = β₀ + μ_pred (additive)
            adjusted_predictions[f'{param}_pred'] = pred_values + intercept
            
        elif link == "log":
            
            scale_factor = np.exp(intercept)

            # Warn if sigma or tau adjustment is extreme.
            # These are positive-constrained parameters — near-zero values
            # cause the SHASH distribution to collapse to a near-delta function,
            # producing catastrophic log-density values. mu and nu don't carry
            # this risk: mu is a location parameter (no concentration effect),
            # nu is a skewness parameter (doesn't affect spread).
            if param in ('sigma', 'tau') and (scale_factor < 0.1 or scale_factor > 10):
                warnings.warn(
                    f"adjust_predictions: {param} scale factor = {scale_factor:.4f} "
                    f"(intercept={intercept:.3f}). This is extreme and may produce "
                    f"near-zero {param} values causing log-density explosion. "
                    f"Check that the transfer site distribution is compatible "
                    f"with the proxy site, or restrict params_to_adjust=['mu'].",
                    RuntimeWarning, stacklevel=2
                )

            adjusted = pred_values * scale_factor

            # Floor sigma and tau after log-link adjustment.
            # 1e-6 is below any meaningful biological value for brain measurements
            # but prevents the SHASH from collapsing to a near-delta function.
            if param in ('sigma', 'tau'):
                n_clipped = int(np.sum(adjusted < 1e-6))
                if n_clipped > 0:
                    warnings.warn(
                        f"adjust_predictions: {n_clipped} {param} values clipped "
                        f"to floor 1e-6 after log-link transfer adjustment.",
                        RuntimeWarning, stacklevel=2
                    )
                adjusted = np.maximum(adjusted, 1e-6)

            adjusted_predictions[f'{param}_pred'] = adjusted
            
            
        elif link == "logit":
            # FIX (T03): this branch previously computed the INVERSE-link algebra
            # mu_pred / (1 + b0 * mu_pred). create_offset_term() builds
            # offset(log(p / (1 - p))) for a logit link, so the refit is on the logit
            # scale and the correct inverse is plogis(logit(p) + b0).
            # Measured on the old code: pred 0.4, b0 0.5 -> 0.3333 instead of 0.5236.
            if np.any((pred_values <= 0) | (pred_values >= 1)):
                raise ValueError(
                    f"logit-link adjustment for '{param}' requires predictions "
                    f"strictly inside (0, 1); got range "
                    f"[{np.nanmin(pred_values)}, {np.nanmax(pred_values)}]."
                )
            logit_pred = np.log(pred_values / (1 - pred_values))
            adjusted = 1.0 / (1.0 + np.exp(-(logit_pred + intercept)))
            if param in ('sigma', 'tau'):
                adjusted = np.maximum(adjusted, 1e-6)
            adjusted_predictions[f'{param}_pred'] = adjusted

        elif link == "inverse":
            # FIX (T04): there was no inverse branch at all - a genuine inverse link
            # fell through to "Unsupported link function" while its correct
            # implementation sat above it, mislabelled as logit.
            # Inverse: 1/mu = b0 + 1/mu_pred  ->  mu = mu_pred / (1 + b0 * mu_pred)
            denominator = 1 + intercept * pred_values
            n_unstable = int(np.sum(np.abs(denominator) < 1e-6))
            if n_unstable > 0:
                warnings.warn(
                    f"adjust_predictions: {n_unstable} {param} values have "
                    f"near-zero denominator under inverse-link adjustment. "
                    f"Results for these observations are unreliable.",
                    RuntimeWarning, stacklevel=2
                )
            # np.divide(..., where=) avoids evaluating the quotient for masked
            # elements at all, rather than computing then discarding it.
            safe = np.abs(denominator) >= 1e-6
            adjusted = np.divide(
                pred_values, denominator,
                out=np.full_like(np.asarray(pred_values, dtype=float), np.nan),
                where=safe
            )
            if param in ('sigma', 'tau'):
                adjusted = np.where(
                    np.isfinite(adjusted),
                    np.maximum(adjusted, 1e-6),
                    adjusted
                )
            adjusted_predictions[f'{param}_pred'] = adjusted


        elif link == "sqrt":
            
            # Sqrt: √μ = β₀ + √μ_pred → μ = (β₀ + √μ_pred)²
            # If intercept is large and negative, the term inside the square
            # goes negative before squaring — this is the wrong branch of the
            # inverse and produces a silently incorrect result.
            inner = intercept + np.sqrt(pred_values)
            if param in ('sigma', 'tau'):
                n_negative = int(np.sum(inner < 0))
                if n_negative > 0:
                    warnings.warn(
                        f"adjust_predictions: {n_negative} {param} values have "
                        f"negative inner term under sqrt-link inverse. "
                        f"The adjustment intercept may be too negative. "
                        f"Results for these observations are unreliable.",
                        RuntimeWarning, stacklevel=2
                    )
            adjusted = inner ** 2
            if param in ('sigma', 'tau'):
                adjusted = np.maximum(adjusted, 1e-6)
            adjusted_predictions[f'{param}_pred'] = adjusted

        else:
            # any other gamlss link: undo the offset the refit was fitted on
            adjusted = _gamlss_link(_gamlss_link(pred_values, link) + intercept, link, inverse=True)
            if param in ('sigma', 'tau'):
                adjusted = np.maximum(adjusted, 1e-6)
            adjusted_predictions[f'{param}_pred'] = adjusted

    return adjusted_predictions


def adjust_predictions_covariate(predictions, gam_refit_name, covariate_data,
                                  params_to_adjust=None):
    """
    Per-subject adjustment using model coefficients when covariates are in the
    refit model.
 
    Does NOT use predict.gamlss() — that function tries to re-evaluate the
    original model call including the training data object, which no longer
    exists after the model is saved and reloaded from RDS.
 
    Instead, coefficients are extracted with coef() (always works on a loaded
    model) and the per-subject linear predictor is computed in Python.
 
    For log link:   mu_adj = mu_pred * exp(lp)
    For identity:   mu_adj = mu_pred + lp
    For logit:      mu_adj = link_inv(logit(mu_pred) + lp)
    For sqrt:       mu_adj = (sqrt(mu_pred) + lp)^2
    For inverse:    mu_adj = 1 / (1/mu_pred + lp)
 
    where lp = beta_0 + beta_1 * covariate_i per subject.

    params_to_adjust: None -> the parameters the refit actually adjusted (read
    from the model); an explicit list must be a subset of those.
    """
    adjusted_predictions = predictions.copy()
 
    available_params = robjects.r(f"{gam_refit_name}$parameters")
    param_names = list(available_params)
 
    # None -> parameters the refit actually adjusted (see adjust_predictions).
    params_to_adjust = _resolve_params_to_adjust(gam_refit_name, params_to_adjust)
 
    # Sort column names longest-first so longer names are matched before
    # shorter prefix names when parsing R coefficient names.
    cov_cols_sorted = sorted(covariate_data.columns, key=len, reverse=True)
 
    for param in params_to_adjust:
        if param not in param_names:
            print(f"Warning: {param} not in model parameters, skipping")
            continue
 
        link      = find_link(gam_refit_name, param)
        pred_vals = adjusted_predictions[f'{param}_pred'].values
 
        # Get coefficients — coef() always works on a loaded model
        # unlike predict.gamlss() which needs the original training data object
        r_result   = robjects.r(f'coef({gam_refit_name}, what="{param}")')
        coef_names = list(r_result.names)
        coef_vals  = list(r_result)
        coef_dict  = dict(zip(coef_names, coef_vals))
 
        # Build per-subject linear predictor from covariate terms only
        # R names dummy variables as {col_name}{level_value} with no separator
        # e.g. "field_strength3 Tesla MRI" for col="field_strength", level="3 Tesla MRI"
        per_subject_lp = np.full(len(covariate_data),
                                 coef_dict.get('(Intercept)', 0.0))

        # Every value of a factor covariate must be a level the refit knows.
        # gamlss stores the full level set (reference level included) in
        # {param}.xlevels, so this catches misspelt or unseen values - including
        # a misspelt reference level, which would otherwise silently receive the
        # reference adjustment. A known level that is simply absent from these
        # rows is fine (e.g. a single-level centile grid, or a 1.5T-only subset).
        _xlev = robjects.r(f'{gam_refit_name}${param}.xlevels')
        _xlev_names = list(_xlev.names) if _xlev.names is not robjects.NULL else []
        for _col, _levels in zip(_xlev_names, _xlev):
            if _col in covariate_data.columns:
                _allowed = {str(v).strip() for v in _levels}
                _seen = set(covariate_data[_col].astype(str).str.strip().unique())
                _unknown = _seen - _allowed
                if _unknown:
                    raise ValueError(
                        f"Covariate '{_col}' has values {sorted(_unknown)} that the "
                        f"adjustment model '{gam_refit_name}' was not fitted with "
                        f"(known levels: {sorted(_allowed)}); they have no coefficient "
                        f"and would silently receive the reference level's adjustment."
                    )
 
        for coef_name, coef_val in coef_dict.items():
            if coef_name == '(Intercept)':
                continue
            matched = False
            for col in cov_cols_sorted:          # longest name first
                # FIX (T01): the exact-match case must be tested BEFORE startswith.
                # For a continuous covariate R names the coefficient exactly the
                # column name, so the old startswith branch produced level_val = ''
                # and an all-False mask - the covariate contributed exactly zero to
                # every adjustment, with no error and no warning.
                if coef_name == col:
                    per_subject_lp += (covariate_data[col].astype(float).values
                                       * coef_val)
                    matched = True
                    break
                if coef_name.startswith(col):    # factor dummy: col + level
                    level_val = coef_name[len(col):]
                    mask = (covariate_data[col].astype(str).str.strip()
                            == level_val.strip())
                    # No rows at this level is legitimate here (validated against
                    # {param}.xlevels above); the term then adds 0 to every row.
                    per_subject_lp += mask.values.astype(float) * coef_val
                    matched = True
                    break
            if not matched:
                raise ValueError(
                    f"Coefficient '{coef_name}' matched no covariate column. "
                    f"Columns available: {list(covariate_data.columns)}. Only "
                    f"additive main effects of plain columns are supported."
                )
 
        # Apply adjustment based on link function
        if link == 'log':
            adjusted_vals = pred_vals * np.exp(per_subject_lp)
 
        elif link == 'identity':
            adjusted_vals = pred_vals + per_subject_lp
 
        elif link == 'logit':
            logit_pred    = np.log(pred_vals / (1 - pred_vals))
            adjusted_vals = 1 / (1 + np.exp(-(logit_pred + per_subject_lp)))
 
        elif link == 'sqrt':
            inner = np.sqrt(pred_vals) + per_subject_lp
            if param in ('sigma', 'tau') and int(np.sum(inner < 0)) > 0:
                warnings.warn(
                    f"adjust_predictions_covariate: {int(np.sum(inner < 0))} "
                    f"{param} values have negative inner term under sqrt-link.",
                    RuntimeWarning, stacklevel=2
                )
            adjusted_vals = inner ** 2
 
        elif link == 'inverse':
            denominator   = 1 / pred_vals + per_subject_lp
            adjusted_vals = np.where(np.abs(denominator) < 1e-9,
                                     np.nan, 1 / denominator)
        else:   # any other gamlss link
            adjusted_vals = _gamlss_link(_gamlss_link(pred_vals, link) + per_subject_lp, link, inverse=True)
 
        # Floor sigma/tau
        if param in ('sigma', 'tau'):
            n_clipped = int(np.sum(adjusted_vals < 1e-6))
            if n_clipped > 0:
                warnings.warn(
                    f"adjust_predictions_covariate: {n_clipped} {param} values "
                    f"clipped to floor 1e-6.",
                    RuntimeWarning, stacklevel=2
                )
            adjusted_vals = np.maximum(adjusted_vals, 1e-6)
 
            pct_tiny = float(np.mean(adjusted_vals < 0.01) * 100)
            if pct_tiny > 5:
                warnings.warn(
                    f"adjust_predictions_covariate: {pct_tiny:.1f}% of adjusted "
                    f"{param} values < 0.01. Consider params_to_adjust=['mu'].",
                    RuntimeWarning, stacklevel=2
                )
 
        adjusted_predictions[f'{param}_pred'] = adjusted_vals
 
    return adjusted_predictions
 

def calculate_z_score_transfer(adjusted_predictions, test_data, y_val, func_name):
    """
    Calculate Z-scores for the test data using adjusted predictions.

    Parameters:
    - adjusted_predictions (pandas.DataFrame): DataFrame with adjusted predictions
    - test_data (pandas.DataFrame): DataFrame with test data
    - y_val (str): Name of the target variable
    - func_name (str): Distribution type (e.g., 'SHASH')

    Returns:
    - numpy.ndarray: Z-scores for the test data
    """
    func_name = 'p' + func_name
    # z-scores need the observed values (before: an R error 'Non-numeric argument')
    if y_val not in test_data.columns:
        raise ValueError(f"The column '{y_val}' is not present in the test data: z-scores need the observed values.")

    # FIX (T18): previously `param_names = adjusted_predictions.columns`, which
    # treated ANY column as a distribution parameter. Attaching a covariate column
    # to the predictions frame turned it into a phantom parameter and the call died
    # inside rpy2 with an opaque conversion error. Select on the suffix explicitly.
    param_names = [c for c in adjusted_predictions.columns if c.endswith('_pred')]
    if not param_names:
        raise ValueError(
            f"No '{{param}}_pred' columns found in adjusted_predictions. "
            f"Columns: {list(adjusted_predictions.columns)}"
        )

    test_data_name = "newdata"
    pushed = []
    try:
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv[test_data_name] = r_test_data
            pushed.append(test_data_name)

            # Set parameters in R environment
            for param in param_names:
                param_pred = adjusted_predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
                pushed.append(param)

            param_names_clean = [name[:-len('_pred')] for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

            _ensure_safe_dist()
            _warn_missing_rows(adjusted_predictions, test_data[y_val].values if y_val in test_data.columns else None,
                               "z-scores")
            r_code = f"""
            m_quantiles <- .normgamlss_safe({func_name}, {test_data_name}${y_val}, {param_inputs})

            # Bound quantiles to avoid infinite z-scores.
            # NOTE: this censors |z| at 4.753424; a subject cannot score beyond it.
            m_quantiles_bounded <- pmax(pmin(m_quantiles, 0.999999), 0.000001)

            z_scores <- qnorm(m_quantiles_bounded, mean = 0, sd = 1)
            z_scores
            """

            z_scores = robjects.r(r_code)
            z_scores = np.array(z_scores)
    finally:
        # FIX (T16): cleanup was unconditional before, so any failure in the R call
        # left `newdata` and the parameter vectors in globalenv for the next site.
        for nm in pushed:
            robjects.r(f"if (exists('{nm}')) rm({nm})")
        robjects.r("if (exists('m_quantiles')) rm(m_quantiles)")
        robjects.r("if (exists('m_quantiles_bounded')) rm(m_quantiles_bounded)")
        robjects.r("if (exists('z_scores')) rm(z_scores)")

    return z_scores


class SiteTransferResult(tuple):
    """Return value of site_transfer().

    Behaves exactly like the original 5-tuple
        (predictions_df, adjusted_predictions, z_scores,
         train_set_index, gam_refit_model_path)
    so existing unpacking keeps working, and carries the information that could
    not previously be recovered from the return values:

    train_set_positions : ndarray
        Positions of the calibration subjects within z_scores / predictions_df.
        train_set_index holds df2 LABELS while z_scores is a bare POSITIONAL array
        over site_data; masking z_scores with the labels selects the wrong subjects
        whenever those label values happen to fall inside [0, n_site).
    z_scores_heldout : ndarray
        z_scores with the calibration subjects removed. Use this for any
        out-of-sample figure or statistic.
    site_index : pandas.Index
        Index of site_data, so a caller can map between the two spaces.
    n_requested, n_realised : int
        Calibration sample size asked for, and actually returned by the sampler.
    converged : bool or None
        Whether the adjustment refit converged.
    """

    def __new__(cls, predictions_df, adjusted_predictions, z_scores,
                train_set_index, gam_refit_model_path, *,
                train_set_positions=None, site_index=None,
                n_requested=None, n_realised=None, converged=None):
        obj = super().__new__(cls, (predictions_df, adjusted_predictions, z_scores,
                                    train_set_index, gam_refit_model_path))
        obj.predictions_df       = predictions_df
        obj.adjusted_predictions = adjusted_predictions
        obj.z_scores             = z_scores
        obj.train_set_index      = train_set_index
        obj.gam_refit_model_path = gam_refit_model_path
        obj.train_set_positions  = train_set_positions
        obj.site_index           = site_index
        obj.n_requested          = n_requested
        obj.n_realised           = n_realised
        obj.converged            = converged
        if z_scores is not None and train_set_positions is not None:
            obj.z_scores_heldout = np.delete(
                np.asarray(z_scores), np.asarray(train_set_positions, dtype=int))
        else:
            obj.z_scores_heldout = None
        return obj


# ============================================================================
# Main Site Transfer Function
# ============================================================================

def _model_name_in_rds(file_path):
    """R object name Gamlss.load_model() will bind this .rds file to (same rule)."""
    if not file_path.endswith('.rds'):
        file_path += '.rds'
    call = robjects.r(
        f'paste(deparse(readRDS("{file_path}")$call), collapse=" ")')[0]
    match = re.search(r'data\s*=\s*(\w+)_traindata', call)
    return match.group(1) if match else "unknown_model"


def _preserve_loaded_main_model(func):
    """
    site_transfer() loads the main model with Gamlss.load_model(), which binds
    it to a fixed R name taken from the file. That overwrote any model the
    caller already had loaded (or fitted) under that name, and the internal
    instance's cleanup then removed it from R, leaving the caller's Gamlss
    object pointing at nothing ("object ... not found").

    This keeps a copy of any existing R object with that name and puts it back
    afterwards - also when the transfer raises - so the session is left as it
    was found. If nothing was loaded under that name, nothing changes.
    """
    @functools.wraps(func)
    def wrapper(main_model_path, *args, **kwargs):
        name = _model_name_in_rds(main_model_path)
        keep = f".gamlss_py_keep_{name}"
        existed = bool(robjects.r(f"exists('{name}')")[0])
        if existed:
            robjects.r(f"{keep} <- {name}")
        try:
            return func(main_model_path, *args, **kwargs)
        finally:
            if existed:
                robjects.r(f"{name} <- {keep}; rm({keep})")
    return wrapper


# ============================================================================
# Per-site worker used internally by multisite_transfer(). Can also be
# called directly for a single-site transfer.
# ============================================================================
 
@_preserve_loaded_main_model
def site_transfer(main_model_path, main_traindata, df2, new_site, selected_site,
                  sample_size, y_val, x_vals, iterations=100, save_folder=None,
                  affected=None, affected_col_name='affected',
                  sampling_strategy='stratified_age', sampling_params=None,
                  params_to_adjust=None,
                  adjustment_covariates=None,
                  covariate_params=None,
                  treat_missing_as_healthy=False,
                  pin_unadjusted_params=False):
    """
    Perform site transfer for a single new site.

    Parameters
    ----------
    main_model_path : str
        Path to the main GAMLSS model.
    main_traindata : pandas.DataFrame
        Training dataset for the main model.
    df2 : pandas.DataFrame
        Test dataset (containing the new site's data).
    new_site : str
        The new site to transfer to.
    selected_site : str
        Proxy site (from the main model's training sites) used to
        calibrate the adjustment.
    sample_size : float or int
        Fraction if 0 < value < 1, or absolute count if >= 1.
    y_val : str
        Name of the target variable.
    x_vals : list of str
        List of predictor variable names.
    iterations : int, default=100
        Number of iterations for the adjustment model.
    save_folder : str, optional
        Folder to save the adjustment model and results.
    affected : array-like, optional
        Array indicating affected status for all of df2.
    affected_col_name : str, default='affected'
        Column name for affected status.
    sampling_strategy : str, default='stratified_age'
        Sampling strategy to use. Options: 'random', 'stratified_age',
        'uniform_age', 'stratified_multi'.
    sampling_params : dict, optional
        Parameters for the sampling strategy.
    params_to_adjust : list, optional
        List of parameters to fit and adjust. If None (default), fits
        and adjusts all available parameters.
    adjustment_covariates : list of str or None, optional
        Column names to include as fixed effects in the GAM refit formula.
        Example: ['field_strength']

        When None (default):
            Behaviour is identical to the original function.
            Refit formula: y ~ 1 + offset(link(mu_pred))
            adjust_predictions() is called (scalar intercept).

        When set:
            The listed columns are added as fixed effects to the formula of
            every parameter named in `covariate_params` (all adjusted
            parameters by default). With the default:
                y             ~ field_strength + offset(link(mu_pred))
                sigma.formula = ~ field_strength + offset(link(sigma_pred))
                nu.formula    = ~ field_strength + offset(link(nu_pred))
                tau.formula   = ~ field_strength + offset(link(tau_pred))
            adjust_predictions_covariate() is called. NOTE: it does NOT use
            predict.gamlss(); it extracts coefficients with coef() and builds the
            per-subject linear predictor in Python (see its own docstring). For
            any parameter NOT in covariate_params the linear predictor reduces
            to the intercept, because coef() returns no covariate terms for it.
            The covariate columns are automatically included in the calibration
            data used to fit the refit.

        Typical use case: pass ['field_strength'] when the calibration pool
        contains subjects scanned at different field strengths and the proxy
        site has a specific field strength (e.g. 3T-only proxy + mixed 1.5T/3T
        calibration subjects).
    covariate_params : list of str or None, optional
        Which distribution parameters receive the `adjustment_covariates` terms
        in their refit formula. Ignored when adjustment_covariates is None.

        When None (default):
            All adjusted parameters get the covariates, i.e. it behaves as
            covariate_params = params_to_adjust.

        When set:
            Only the listed parameters get covariate terms; the rest keep an
            offset-only formula and therefore receive a plain intercept
            adjustment. Pass ['mu'] to put the covariate on the location
            parameter alone:
                y             ~ field_strength + offset(link(mu_pred))
                sigma.formula = ~ offset(link(sigma_pred))
                nu.formula    = ~ offset(link(nu_pred))
                tau.formula   = ~ offset(link(tau_pred))

        Must be a subset of params_to_adjust: a parameter that is not being
        adjusted either gets no formula at all or (with
        pin_unadjusted_params=True) is deliberately pinned to the main model's
        predictions, so a covariate term on it would be silently discarded.
        Passing one raises rather than being ignored.

        Note for the scoring-side helpers (z_score_transfer, centiles_transfer,
        get_transfer_predictions, get_transfer_predictions_and_zscores): they do
        NOT need this argument. They read coefficients back per parameter with
        coef(), so which parameters carry covariate terms is recovered from the
        saved model itself. Only `adjustment_covariates` has to match there.

    Returns
    -------
    SiteTransferResult - unpacks exactly like the original 5-tuple
        (predictions_df, adjusted_predictions, z_scores,
         train_set_index, gam_refit_model_path)
    and additionally exposes, as attributes:
        .train_set_positions  positions of the calibration subjects within
                              z_scores / predictions_df (train_set_index holds
                              df2 LABELS; z_scores is POSITIONAL over site_data)
        .z_scores_heldout     z_scores with the calibration subjects removed
        .site_index           index of site_data, for mapping between the spaces
        .n_requested / .n_realised   calibration size asked for vs returned
        .converged            whether the adjustment refit converged
    """
 
    # ── Default sampling params (unchanged) ─────────────────────────────────
    if sampling_params is None:
        if sampling_strategy == 'random':
            sampling_params = {'random_state': 42}
        elif sampling_strategy == 'stratified_age':
            sampling_params = {'age_col': 'age', 'n_bins': 10, 'random_state': 42}
        elif sampling_strategy == 'uniform_age':
            sampling_params = {'age_col': 'age', 'jitter_range': 2, 'random_state': 42}
        elif sampling_strategy == 'stratified_multi':
            sampling_params = {'stratify_cols': ['age', 'sex'], 'age_col': 'age',
                               'n_age_bins': 5, 'random_state': 42}
 
    # ── Validate adjustment_covariates ───────────────────────────────────────
    if adjustment_covariates is not None:
        missing = [c for c in adjustment_covariates if c not in df2.columns]
        if missing:
            raise ValueError(
                f"adjustment_covariates columns not found in df2: {missing}. "
                f"Available: {list(df2.columns)}"
            )

    # ── Validate covariate_params (shape only; membership checked once the
    #    model's parameter list is known, further down) ───────────────────────
    if covariate_params is not None:
        if isinstance(covariate_params, str):
            raise TypeError(
                f"covariate_params must be a list of parameter names, not a bare "
                f"string. Did you mean ['{covariate_params}']?"
            )
        covariate_params = list(covariate_params)
        if not adjustment_covariates:
            warnings.warn(
                f"site_transfer [{new_site}]: covariate_params={covariate_params} "
                f"was passed but adjustment_covariates is None, so there are no "
                f"covariate terms to place. covariate_params is ignored.",
                RuntimeWarning
            )
 
    # ── Load main model (unchanged) ──────────────────────────────────────────
    main_model = Gamlss.load_model(main_model_path)
 
    columns   = x_vals + [y_val]
    site_mask = (df2['site'] == new_site)
    site_data = df2[site_mask].copy()
    if len(site_data) == 0:
        raise ValueError(f"No rows in df2 for site '{new_site}'.")

    # FIX (T07): `affected` is documented as covering all of df2, but site_data is a
    # subset, so _filter_healthy_subjects raised a length mismatch on every
    # multi-site call that passed the array explicitly. Subset it alongside the data.
    if affected is not None:
        affected = np.asarray(affected)
        if len(affected) == len(df2):
            affected = pd.Series(affected, index=df2.index)[site_mask].values
        elif len(affected) != len(site_data):
            raise ValueError(
                f"'affected' has length {len(affected)}, which matches neither df2 "
                f"({len(df2)}) nor the '{new_site}' subset ({len(site_data)})."
            )

    # FIX (T14/T15): record each row's POSITION within site_data before sampling.
    # z_scores and predictions_df are positional over site_data while
    # train_set_index holds df2 labels, and the two cannot be bridged from the
    # return values alone. A column survives any index reset a sampler performs.
    #
    # NOTE: the name must NOT start with '_'. stratified_multifeature_sampling
    # drops every underscore-prefixed column as a helper on the way out, which
    # silently ate an earlier '_pos_tmp' and produced a KeyError here.
    _POS = 'sitepos_tmp'
    if _POS in site_data.columns:
        raise ValueError(
            f"df2 already contains a column named '{_POS}', which site_transfer "
            f"uses internally for positional bookkeeping. Rename it."
        )
    site_data[_POS] = np.arange(len(site_data))

    # Filter healthy subjects
    healthy_samples = _filter_healthy_subjects(
        site_data, affected=affected, affected_col_name=affected_col_name,
        treat_missing_as_healthy=treat_missing_as_healthy
    )

    # Apply sampling strategy
    site_sub_data = _apply_sampling_strategy(
        healthy_samples, sample_size, sampling_strategy, sampling_params
    )
    train_set_index = list(site_sub_data.index)
    if _POS not in site_sub_data.columns:
        raise RuntimeError(
            f"sampling strategy '{sampling_strategy}' dropped the internal "
            f"'{_POS}' column, so calibration positions cannot be recovered."
        )
    train_set_positions = site_sub_data[_POS].to_numpy()
    site_sub_data       = site_sub_data.drop(columns=[_POS]).reset_index(drop=True)

    # FIX (T12): stratified samplers can return a different count than requested
    # (max(1, ...) per stratum is a floor, and the top-up only adds). Surface it
    # rather than leaving the realised n only in a print.
    n_requested = _resolve_n_samples(healthy_samples, sample_size)
    n_realised  = len(site_sub_data)
    if n_realised != n_requested:
        warnings.warn(
            f"site_transfer [{new_site}]: requested {n_requested} calibration "
            f"subjects, strategy '{sampling_strategy}' returned {n_realised}. Use "
            f"the realised count on any sample-size axis.",
            RuntimeWarning
        )
 
    # Print sampling summary (unchanged)
    print(f"Site: {new_site} | Strategy: {sampling_strategy}")
    print(f"  Total samples:                   {len(site_data)}")
    print(f"  Healthy samples:                 {len(healthy_samples)}")
    print(f"  Training samples for adjustment: {len(site_sub_data)}")
    age_col = sampling_params.get('age_col', 'age')
    if age_col in site_sub_data.columns:
        print(f"  Age range in sample:             "
              f"[{site_sub_data[age_col].min():.1f}, {site_sub_data[age_col].max():.1f}]")
    if adjustment_covariates:
        print(f"  Adjustment covariates:           {adjustment_covariates}")
        print(f"  Covariates applied to params:    "
              f"{covariate_params if covariate_params is not None else 'all adjusted'}")
    print()
 
    # ── Prepare data with proxy site label (unchanged) ───────────────────────
    site_data1      = site_data.copy()
    site_data1      = site_data1.loc[:, columns]   # drops _pos_tmp by construction
    site_data1['site'] = selected_site
 
    # ── Full-site predictions from main model (unchanged) ────────────────────
    predictions_df = main_model.predict_all(site_data1, train_data=main_traindata)
 
    # ── Calibration subset data (includes covariate columns when set) ───────
    if adjustment_covariates:
        extra_cols  = [c for c in adjustment_covariates if c not in columns]
        calib_cols  = columns + extra_cols
    else:
        calib_cols  = columns
 
    site_sub_data1          = site_sub_data.loc[:, calib_cols].copy()
    site_sub_data1['site']  = selected_site

    # FIX (T02): a factor level present when scoring but absent from the calibration
    # fit gets no coefficient, so adjust_predictions_covariate silently gives those
    # subjects the REFERENCE level's adjustment. The check has to live here - the
    # prediction-side function never sees the calibration frame, and the reference
    # level is by definition the one with no coefficient.
    if adjustment_covariates:
        for _c in adjustment_covariates:
            if not str(_c).isidentifier():
                raise ValueError(
                    f"adjustment_covariates must be plain column names; got '{_c}'. "
                    f"Interactions and I() terms are not supported by the "
                    f"coefficient parser in adjust_predictions_covariate()."
                )
            # a numeric covariate is a linear term (one slope), not a set of levels
            if (pd.api.types.is_numeric_dtype(site_data[_c])
                    and not pd.api.types.is_bool_dtype(site_data[_c])):
                continue
            _calib = set(site_sub_data1[_c].astype(str).str.strip().unique())
            _all   = set(site_data[_c].astype(str).str.strip().unique())
            _unseen = _all - _calib
            if _unseen:
                raise ValueError(
                    f"Covariate '{_c}': levels {sorted(_unseen)} appear in the "
                    f"'{new_site}' data but not in the calibration sample, so they "
                    f"have no coefficient and would silently receive the reference "
                    f"level's adjustment. Calibration levels: {sorted(_calib)}."
                )
 
    new_site_subpred = main_model.predict_all(site_sub_data1, train_data=main_traindata)
 
    # ── Get model parameter names ────────────────────────────────────────────
    # parameters a family keeps fixed (e.g. nu, tau of NET) have no formula and
    # are not refit; the refit family keeps them at the same fixed values
    param_names      = _modeled_params(main_model.model_name)
 
    if params_to_adjust is None:
        params_to_adjust = param_names
    for p in params_to_adjust:
        if p not in param_names:
            raise ValueError(
                f"Parameter '{p}' not available in model. Available: {param_names}"
            )

    # ── Resolve covariate_params ─────────────────────────────────────────────
    # Default: every adjusted parameter carries the covariate terms. A parameter
    # outside params_to_adjust either gets no .formula at all or is pinned by
    # pin_unadjusted_params, so a covariate term on it would be discarded
    # without trace - reject instead of silently dropping it.
    if adjustment_covariates:
        if covariate_params is None:
            covariate_params = list(params_to_adjust)
        else:
            _bad = [p for p in covariate_params if p not in param_names]
            if _bad:
                raise ValueError(
                    f"covariate_params entries not available in model: {_bad}. "
                    f"Available: {param_names}"
                )
            _not_adjusted = [p for p in covariate_params
                             if p not in params_to_adjust]
            if _not_adjusted:
                raise ValueError(
                    f"covariate_params {_not_adjusted} are not in params_to_adjust "
                    f"({list(params_to_adjust)}). A parameter that is not being "
                    f"adjusted gets no covariate coefficient applied, so the term "
                    f"would be silently discarded. Add them to params_to_adjust or "
                    f"drop them from covariate_params."
                )
    else:
        covariate_params = []
 
    # ── Push calibration predictions as R temp variables (unchanged) ─────────
    for param in param_names:
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_data = robjects.conversion.py2rpy(new_site_subpred[f'{param}_pred'])
            robjects.globalenv[f'{param}_pred_temp'] = r_data
 
    # ── Build R formula ──────────────────────────────────────────────────────
    sample_size_label = int(sample_size * 100) if sample_size < 1 else int(sample_size)
    gam_refit_name    = f'gam_refit_{new_site}_{sample_size_label}'
 
    print(f"Creating adjustment model: {gam_refit_name}")
    print(f"  Adjusting parameters: {params_to_adjust}")
    if adjustment_covariates:
        print(f"  Covariate terms on:   {covariate_params}")

    _unadjusted = [p_ for p_ in param_names if p_ not in params_to_adjust]
    if _unadjusted and not pin_unadjusted_params:
        warnings.warn(
            f"site_transfer [{new_site}]: {_unadjusted} are not in params_to_adjust "
            f"and will be refit as free constants on the {len(site_sub_data1)} "
            f"calibration subjects (gamlss defaults them to ~1), discarding the main "
            f"model's per-subject predictions for them during the fit. The returned "
            f"values for these parameters are unaffected. Pass "
            f"pin_unadjusted_params=True to hold them at the main model's values.",
            RuntimeWarning
        )
 
    # Covariate terms are added per parameter, controlled by covariate_params
    # (resolved above; defaults to every adjusted parameter, empty when
    # adjustment_covariates is None). FIX (T20): cov_str used to be spliced
    # unconditionally into every parameter's formula with no way to restrict it,
    # so e.g. field_strength always picked up its own fitted coefficient in
    # sigma.formula and was applied as a per-subject sigma adjustment via
    # adjust_predictions_covariate's coefficient loop - silently, since that
    # function just consumes whatever coef() returns per parameter.
    _cov_terms = ' + '.join(adjustment_covariates) if adjustment_covariates else ''

    def _cov_str(param):
        """Covariate prefix for this parameter's formula ('' if it gets none)."""
        return f"{_cov_terms} + " if (_cov_terms and param in covariate_params) else ''

    if 'mu' in params_to_adjust:
        r_code = (
            f"model <- gamlss(y ~ {_cov_str('mu')}"
            f"{create_offset_term('mu', find_link(main_model.model_name, 'mu'), suffix='_pred_temp')},\n"
        )
    else:
        # mu is not being adjusted, so it cannot be in covariate_params either
        # (rejected above) - the base formula is a bare intercept.
        r_code = f"model <- gamlss(y ~ 1,\n"

    for param in [p for p in param_names if p != 'mu']:   # sigma, nu, tau (mu may be fixed, e.g. PARETO1o)
        _link = find_link(main_model.model_name, param)
        _off  = create_offset_term(param, _link, suffix='_pred_temp')
        if param in params_to_adjust:
            r_code += f"{param}.formula = ~ {_cov_str(param)}{_off},\n"
        elif pin_unadjusted_params:
            # FIX (T05), OPT-IN. A parameter omitted from params_to_adjust gets no
            # .formula, so gamlss defaults it to ~1 and fits a free constant on the
            # calibration subjects, discarding the main model's per-subject values.
            # '-1 +' suppresses the intercept so the offset alone determines the
            # parameter, pinning it at the main model's predictions.
            #
            # Default is False deliberately. In a SHASH simulation at n=48 the pinned
            # fit was MORE biased than the free one (-0.063 vs -0.026 on a true 0.600)
            # with 7/20 replicates failing to converge, so this is not established as
            # an improvement. Enable only after checking it on your own data.
            r_code += f"{param}.formula = ~ -1 + {_off},\n"
 
    r_code = r_code.rstrip('\n')
    # the main model's own links: the offsets above are on that scale, and a family
    # called with no arguments would take its default links (GA(mu.link = "identity"))
    family  = robjects.r(f"{main_model.model_name}$family")[0]
    family_call = robjects.r(f'''local({{ m <- {main_model.model_name}; f <- m$family[1]; a <- names(formals(get(f)))
        l <- vapply(m$parameters, function(p) {{ k <- paste0(p, ".link")
            if (k %in% a && !is.null(m[[k]])) sprintf('%s = "%s"', k, m[[k]]) else NA_character_ }}, "")
        paste0(f, "(", paste(l[!is.na(l)], collapse = ", "), ")") }})''')[0]
    r_code += f"\n    family = {family_call},\n    method = RS({iterations})\n)"
 
    # ── Fit the refit model (unchanged) ──────────────────────────────────────
    # the covariate terms are predictors of the refit, so fit() expects them in x_vals
    refit_x_vals = list(x_vals) + [c for c in (adjustment_covariates or []) if c not in x_vals]
    gamlss_model_refit = Gamlss(gam_refit_name, refit_x_vals, y_val)
    try:
        try:
            gamlss_model_refit.fit(r_code=r_code, data=site_sub_data1)
        except Exception as fit_error:
            # gamlss's default start values can be far off for some families
            # (e.g. WEI2's mu ~ 1e-16, GIG) and the RS loop stops on a NaN deviance.
            # Retry from the main model's own predictions (adjustment 0); the
            # default start is kept whenever it works, so those results do not change.
            starts = ", ".join(f"{p}.start = {p}_pred_temp" for p in param_names)
            warnings.warn(
                f"site_transfer [{new_site}]: the adjustment model failed with gamlss's default start "
                f"values ({str(fit_error).strip()[:120]}); refitting from the main model's predictions.",
                RuntimeWarning)
            gamlss_model_refit.fit(r_code=r_code.replace("\n    family = ", f"\n    {starts},\n    family = ", 1),
                                   data=site_sub_data1)
    finally:
        # FIX (T16): cleanup used to be unconditional, so a failed fit left the
        # {param}_pred_temp vectors in globalenv for the next site to trip over.
        # predict_all() also leaves m_predicted behind on every call (root cause is
        # in gamlss_main.predict_all); swept here so it does not accumulate.
        for _p in param_names:
            robjects.r(f"if (exists('{_p}_pred_temp')) rm({_p}_pred_temp)")
        robjects.r("if (exists('m_predicted')) rm(m_predicted)")

    # FIX (T06): the adjustment intercept was used regardless of whether the refit
    # converged. This must run BEFORE `del gamlss_model_refit`, which removes the R
    # object (Gamlss.__del__ rm()s any object still carrying its ownership tag).
    converged = None
    try:
        converged = bool(robjects.r(f'{gam_refit_name}$converged')[0])
    except Exception:
        pass
    if converged is False:
        warnings.warn(
            f"site_transfer [{new_site}]: adjustment model did not converge in "
            f"{iterations} RS cycles (n={len(site_sub_data1)}, "
            f"params={params_to_adjust}). Adjustment intercepts are unreliable; "
            f"raise `iterations` or exclude this cell.",
            RuntimeWarning
        )
 
    # ── Clean up R temp variables (unchanged) ────────────────────────────────
    # (temp globals are now removed in the finally block above)
 
    # ── Apply adjustments (covariate-aware version when set) ────────────────
    if adjustment_covariates:
        # covariate_data: same rows/order as predictions_df (= site_data rows)
        covariate_data = site_data[adjustment_covariates].reset_index(drop=True)
        adjusted_predictions = adjust_predictions_covariate(
            predictions_df, gam_refit_name,
            covariate_data   = covariate_data,
            params_to_adjust = params_to_adjust,
        )
    else:
        adjusted_predictions = adjust_predictions(
            predictions_df, gam_refit_name, params_to_adjust=params_to_adjust
        )
 
    # ── Post-adjustment sigma/tau sanity check (unchanged) ───────────────────
    for _param in ['sigma', 'tau']:
        _col = f'{_param}_pred'
        if _col in adjusted_predictions.columns:
            _vals    = adjusted_predictions[_col].values
            _pct_tiny = float(np.mean(_vals < 0.01) * 100)
            if _pct_tiny > 5:
                warnings.warn(
                    f"site_transfer [{new_site}]: {_pct_tiny:.1f}% of adjusted "
                    f"{_param} values < 0.01. Consider params_to_adjust=['mu'].",
                    RuntimeWarning
                )
 
    # ── Calculate z-scores (unchanged) ───────────────────────────────────────
    z_scores = calculate_z_score_transfer(
        adjusted_predictions, site_data1, y_val, func_name=family
    )
 
    # ── Save model (unchanged) ───────────────────────────────────────────────
    gam_refit_model_path = None
    if save_folder is not None:
        import os
        os.makedirs(save_folder, exist_ok=True)
        gam_refit_model_path = os.path.join(save_folder, f'{gam_refit_name}.rds')
        gamlss_model_refit.save_model(gam_refit_model_path)
        print(f"✓ Adjustment model saved: {gam_refit_model_path}")
 
    del gamlss_model_refit

    # FIX (T14/T15): still a 5-tuple, so every existing
    #     a, b, c, train_set_index, path = site_transfer(...)
    # keeps working unchanged. The extra information is exposed as attributes:
    #     res.train_set_positions -> positions into z_scores / predictions_df
    #     res.z_scores_heldout    -> z_scores with calibration subjects removed
    return SiteTransferResult(
        predictions_df, adjusted_predictions, z_scores,
        train_set_index, gam_refit_model_path,
        train_set_positions=train_set_positions,
        site_index=site_data.index,
        n_requested=n_requested,
        n_realised=n_realised,
        converged=converged,
    )


# ============================================================================
# Multi-Site Transfer Function
# ============================================================================

def multisite_transfer(main_model_path, main_traindata, df2, new_sites, selected_sites, 
                       sample_sizes, y_val, x_vals, iterations=100, save_folder=None, 
                       file_name=None, affected=None, affected_col_name='affected',
                       sampling_strategy='stratified_age', sampling_params=None, params_to_adjust=None,
                       treat_missing_as_healthy=False, pin_unadjusted_params=False,
                       adjustment_covariates=None, covariate_params=None):
    """
    Perform site transfer for multiple new sites with configurable sampling.
    
    Parameters:
    - main_model_path (str): Path to the main GAMLSS model
    - main_traindata (pandas.DataFrame): Training dataset for the main model
    - df2 (pandas.DataFrame): Test dataset
    - new_sites (list of str): List of new sites to transfer to
    - selected_sites (str or list of str): Single proxy site or list of proxy sites
    - sample_sizes (float, int, or list): Single value or list of values per site.
        Each value is a fraction if 0 < value < 1, or absolute count if >= 1.
    - y_val (str): Name of the target variable
    - x_vals (list of str): List of predictor variable names
    - iterations (int): Number of iterations for adjustment model (default=100)
    - save_folder (str, optional): Folder to save models and results
    - file_name (str, optional): File name to save results dictionary
    - affected (array-like, optional): Array indicating affected status for all of df2
    - affected_col_name (str): Column name for affected status (default='affected')
    - sampling_strategy (str): Sampling strategy to use (default='stratified_age')
        Options: 'random', 'stratified_age', 'uniform_age', 'stratified_multi'
    - sampling_params (dict, optional): Parameters for the sampling strategy (see site_transfer)
    - params_to_adjust (list, optional): List of parameters to fit and adjust.
        If None (default), fits and adjusts all available parameters.
    - adjustment_covariates (list of str or None, optional): Covariates to include in GAM refit.
    - covariate_params (list of str or None, optional): Which distribution
        parameters receive the covariate terms. If None (default), all adjusted
        parameters do. Pass ['mu'] for the location parameter only. Must be a
        subset of params_to_adjust. Ignored when adjustment_covariates is None.
        See site_transfer for details.

    Returns:
    - dict: Dictionary with results for each new site
    """
    
    # Ensure new_sites, selected_sites and fractions are lists. One site or size may be
    # given on its own, also a number-coded site or a numpy number (before, new_sites='S1'
    # was read letter by letter, and a single number site raised a TypeError)
    def _is_one(value):
        return isinstance(value, (str, bytes)) or not hasattr(value, '__iter__')
    if _is_one(new_sites):
        new_sites = [new_sites]
    if _is_one(selected_sites):
        selected_sites = [selected_sites] * len(new_sites)
    if _is_one(sample_sizes):
        sample_sizes = [sample_sizes] * len(new_sites)
    
    assert len(new_sites) == len(selected_sites) == len(sample_sizes), \
        "Length mismatch: new_sites, selected_sites, and sample_sizes must have same length"
    
    # Set default sampling parameters if not provided
    if sampling_params is None:
        if sampling_strategy == 'random':
            sampling_params = {'random_state': 42}
        elif sampling_strategy == 'stratified_age':
            sampling_params = {'age_col': 'age', 'n_bins': 10, 'random_state': 42}
        elif sampling_strategy == 'uniform_age':
            sampling_params = {'age_col': 'age', 'jitter_range': 2, 'random_state': 42}
        elif sampling_strategy == 'stratified_multi':
            sampling_params = {'stratify_cols': ['age', 'sex'], 'age_col': 'age', 
                              'n_age_bins': 5, 'random_state': 42}
    
    # Create models subfolder
    models_folder = None
    if save_folder is not None:
        models_folder = os.path.join(save_folder, 'adjustment_models')
        if not os.path.exists(models_folder):
            os.makedirs(models_folder)
        print(f"=" * 70)
        print(f"Adjustment models will be saved to: {models_folder}")
        print(f"Sampling strategy: {sampling_strategy}")
        print(f"Sampling parameters: {sampling_params}")
        print(f"=" * 70)
        print()
    
    results = {}
    
    for new_site, selected_site, sample_size in tqdm(
        zip(new_sites, selected_sites, sample_sizes), 
        total=len(new_sites),
        desc="Processing sites"
    ):
        print(f"\n{'='*70}")
        print(f"Processing: {new_site} (proxy: {selected_site}, sample_size: {sample_size})")
        print(f"{'='*70}")
        
        
        _res = site_transfer(
            main_model_path, main_traindata, df2, new_site, selected_site,
            sample_size, y_val, x_vals, iterations, save_folder=models_folder,
            affected=affected, affected_col_name=affected_col_name,
            sampling_strategy=sampling_strategy, sampling_params=sampling_params,
            treat_missing_as_healthy=treat_missing_as_healthy,
            pin_unadjusted_params=pin_unadjusted_params,
            params_to_adjust=params_to_adjust,
            adjustment_covariates=adjustment_covariates,
            covariate_params=covariate_params,
        )


        (predictions_df, adjusted_predictions, z_scores,
         train_set_index, model_path) = _res

        results[new_site] = {
            "unadjusted_predictions": predictions_df,
            "adjusted_predictions": adjusted_predictions,
            "z_scores": z_scores,
            "train_set_index": train_set_index,
            # FIX (T14/T15): positions into z_scores, and the held-out array, so a
            # caller never has to reconstruct the mapping from df2 labels.
            "train_set_positions": _res.train_set_positions,
            "z_scores_heldout": _res.z_scores_heldout,
            "site_index": _res.site_index,
            "n_requested": _res.n_requested,
            "n_realised": _res.n_realised,
            "converged": _res.converged,
            "selected_site": selected_site,
            "sample_size": sample_size,
            "sampling_strategy": sampling_strategy,
            "sampling_params": sampling_params,
            "params_to_adjust": params_to_adjust,
            # Recorded so the scoring-side helpers can be called with the same
            # adjustment_covariates the refit was fitted with.
            "adjustment_covariates": adjustment_covariates,
            "covariate_params": covariate_params,
            "gam_refit_model_path": model_path
        }
    
    # Save results dictionary
    if save_folder is not None and file_name is not None:
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        file_path = os.path.join(save_folder, file_name)
        with open(file_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\n{'='*70}")
        print(f"✓ Results dictionary saved to: {file_path}")
        print(f"{'='*70}")
    
    return results


# ============================================================================
# Visualization Function
# ============================================================================

def plot_sampling_coverage(original_data, sampled_data, age_col='age', 
                          title='Sampling Coverage', save_path=None, save_pdf=False,
                          axes=None):
    """
    Visualize how well the sampling covers the age distribution.
    
    Parameters:
    - original_data (pandas.DataFrame): Original full dataset
    - sampled_data (pandas.DataFrame): Sampled subset
    - age_col (str): Name of age column (default='age')
    - title (str): Plot title
    - save_path (str, optional): Path to save the figure
    - save_pdf (bool): If True, additionally save a vector .pdf copy
        alongside the primary saved image (default is False).
    - axes (array-like of 3 matplotlib.axes.Axes, optional): Existing Axes
        (e.g. axes[0:3] of a larger figure) to draw the three panels into,
        for composing this into your own figure/subplot grid. If provided,
        this function draws into them instead of creating its own figure,
        and skips plt.show()/save_path (you control display and saving).
        If None (default), behavior is unchanged from before.
    
    Returns:
    - (fig, axes): the matplotlib Figure and the array of 3 Axes used, so
      you can keep customizing after this call.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from normgamlss.plot_style import apply_publication_style, BLUE, VERMILION

    apply_publication_style()
    color_original = BLUE
    color_sampled = VERMILION

    externally_provided_axes = axes is not None
    if externally_provided_axes:
        fig = axes[0].figure
    else:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Histogram comparison
    axes[0].hist(original_data[age_col], bins=30, alpha=0.45, label='Original', 
                 density=True, color=color_original, edgecolor='none')
    axes[0].hist(sampled_data[age_col], bins=30, alpha=0.45, label='Sampled', 
                 density=True, color=color_sampled, edgecolor='none')
    axes[0].set_xlabel('Age', fontsize=13)
    axes[0].set_ylabel('Density', fontsize=13)
    axes[0].set_title('Age Distribution', fontsize=14)
    axes[0].legend(fontsize=11)
    
    # Cumulative distribution
    axes[1].hist(original_data[age_col], bins=50, alpha=0.9, label='Original', 
                cumulative=True, density=True, histtype='step', linewidth=2.0, color=color_original)
    axes[1].hist(sampled_data[age_col], bins=50, alpha=0.9, label='Sampled',
                cumulative=True, density=True, histtype='step', linewidth=2.0, color=color_sampled)
    axes[1].set_xlabel('Age', fontsize=13)
    axes[1].set_ylabel('Cumulative Density', fontsize=13)
    axes[1].set_title('Cumulative Distribution', fontsize=14)
    axes[1].legend(fontsize=11)
    
    # Scatter plot showing sampling locations
    axes[2].scatter(original_data[age_col], np.zeros(len(original_data)), 
                   alpha=0.25, s=18, color=color_original, linewidths=0, label='Original')
    axes[2].scatter(sampled_data[age_col], np.ones(len(sampled_data)), 
                   alpha=0.7, s=32, color=color_sampled, linewidths=0, marker='^', label='Sampled')
    axes[2].set_xlabel('Age', fontsize=13)
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(['Original', 'Sampled'])
    axes[2].set_title('Sample Locations', fontsize=14)
    axes[2].legend(fontsize=11)
    
    # Add statistics (figure-level annotation -- only meaningful when we own
    # the whole figure; skipped when composing into the caller's own figure)
    if not externally_provided_axes:
        stats_text = f"Original: n={len(original_data)}, " \
                     f"range=[{original_data[age_col].min():.1f}, {original_data[age_col].max():.1f}]\n" \
                     f"Sampled: n={len(sampled_data)}, " \
                     f"range=[{sampled_data[age_col].min():.1f}, {sampled_data[age_col].max():.1f}]"
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=11, 
                 bbox=dict(boxstyle='round', facecolor='#f0f0f0', edgecolor='none', alpha=0.8))

        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
        fig.tight_layout(rect=[0, 0.05, 1, 0.96])

    if save_path and not externally_provided_axes:
        fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
        if save_pdf:
            pdf_path = os.path.splitext(save_path)[0] + '.pdf'
            fig.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Figure saved to: {pdf_path}")
    
    if not externally_provided_axes:
        plt.show()

    return fig, axes

# ============================================================================
# Centiles Transfer Function (for plotting)
# ============================================================================

def centiles_transfer(main_model, gam_refit_path, test_data, train_data, 
                     centiles=[3, 10, 25, 50, 75, 90, 97], func_name=None, params_to_adjust=None,
                     adjustment_covariates=None):
    """
    Calculate centiles with site transfer adjustments by loading a saved model.
    
    This function is designed to work with plot_centiles() for visualization.
    
    Parameters:
    - main_model (Gamlss): The main GAMLSS model object
    - gam_refit_path (str): Path to the saved adjustment model (.rds file)
    - test_data (pandas.DataFrame): DataFrame with test data
    - train_data (pandas.DataFrame): DataFrame with training data
    - centiles (list): List of centiles to calculate (default=[3,10,25,50,75,90,97])
    - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
        older code keeps working (a different family raises an error); passing it shows a FutureWarning
        and it will be removed in the next version.
    - params_to_adjust (list, optional): Which parameters were adjusted.
        If None (default), read from the adjustment model (the parameters
        site_transfer actually adjusted).
    - adjustment_covariates : list of str or None, optional
        See z_score_transfer for description.

    Returns:
    - numpy.ndarray: Adjusted centile values with shape (n_samples, n_centiles)
    
    Raises:
    - ValueError: If y_val not in train_data
    - FileNotFoundError: If gam_refit_path doesn't exist
    """
    func_name = main_model._func_name(func_name)

    if centiles is None:
        centiles = [3, 10, 25, 50, 75, 90, 97]
    from normgamlss.gamlss_main import _check_centiles
    _check_centiles(centiles)
 
    if train_data is not None and main_model.y_val not in train_data.columns:
        raise ValueError(
            f"Column '{main_model.y_val}' not in training data."
        )
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
 
    func_name_q     = 'q' + func_name
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name  = gam_refit_model.model_name
 
    try:
        predictions = main_model.predict_all(test_data, train_data, transform=True)
 
        if adjustment_covariates:
            covariate_data = test_data[adjustment_covariates].reset_index(drop=True)
            adjusted = adjust_predictions_covariate(
                predictions, gam_refit_name, covariate_data, params_to_adjust
            )
        else:
            adjusted = adjust_predictions(
                predictions, gam_refit_name, params_to_adjust=params_to_adjust
            )
 
        param_names = adjusted.columns
        train_data_name = f"{main_model.model_name}_traindata"
        test_data_name  = f"{main_model.model_name}_newdata"
 
        with localconverter(robjects.default_converter + pandas2ri.converter):
            robjects.globalenv[train_data_name] = robjects.NULL if train_data is None else robjects.conversion.py2rpy(train_data)
            robjects.globalenv[test_data_name]  = robjects.conversion.py2rpy(test_data)
            for param in param_names:
                robjects.globalenv[param] = robjects.FloatVector(adjusted[param].values)
 
            param_names_clean = [n.replace('_pred', '') for n in param_names]
            param_inputs      = ", ".join(
                [f"{p} = {p}_pred" for p in param_names_clean]
            )
            centiles_r = robjects.FloatVector([c / 100 for c in centiles])
            robjects.globalenv['centiles'] = centiles_r
 
            _ensure_safe_dist()
            _warn_missing_rows(adjusted, None, "centiles")
            r_code = f"""
            centile_values <- sapply(centiles, function(p) {{
                .normgamlss_safe({func_name_q}, p, {param_inputs})
            }})
            centile_values
            """
            centile_values = np.array(robjects.r(r_code))
 
        robjects.r(f'rm({train_data_name}, {test_data_name}, centiles)')
        for param in param_names:
            robjects.r(f'rm({param})')
 
    finally:
        del gam_refit_model
 
    # one row per subject and one column per centile, also for a single subject (R gave a
    # plain vector of the centiles) or none (an empty table)
    if len(adjusted) == 0:
        return np.empty((0, len(centiles)))
    return np.asarray(centile_values, dtype=float).reshape(len(adjusted), len(centiles))


# ============================================================================
# Z-Score Transfer Function (for plotting)
# ============================================================================

def z_score_transfer(main_model, gam_refit_path, test_data, train_data,
                     func_name=None, params_to_adjust=None,
                     adjustment_covariates=None):  
    """
    Calculate z-scores with site transfer adjustments by loading a saved model.
    
    This function is designed to work with plot_z_scores() for visualization.
    
    Parameters:
    - main_model (Gamlss): The main GAMLSS model object
    - gam_refit_path (str): Path to the saved adjustment model (.rds file)
    - test_data (pandas.DataFrame): DataFrame with test data
    - train_data (pandas.DataFrame): DataFrame with training data
    - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
        older code keeps working (a different family raises an error); passing it shows a FutureWarning
        and it will be removed in the next version.
    - params_to_adjust (list, optional): Which parameters were adjusted.
        If None (default), read from the adjustment model (the parameters
        site_transfer actually adjusted).
    - adjustment_covariates : list of str or None, optional
        Column names in test_data used as covariates in the adj model.
        Example: ['field_strength']
        When None (default): uses scalar adjust_predictions (original behaviour).
        When set: uses per-subject adjust_predictions_covariate.
        Must match what was passed to site_transfer when fitting the adj model.

        
    Returns:
    - numpy.ndarray: Z-scores with transfer adjustments
    
    Raises:
    - FileNotFoundError: If gam_refit_path doesn't exist
    """
    func_name = main_model._func_name(func_name)
    
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
 
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name  = gam_refit_model.model_name
 
    try:
        predictions = main_model.predict_all(test_data, train_data, transform=True)
 
        if adjustment_covariates:                                    
            covariate_data = test_data[adjustment_covariates].reset_index(drop=True)
            adjusted = adjust_predictions_covariate(
                predictions, gam_refit_name, covariate_data, params_to_adjust
            )
        else:
            adjusted = adjust_predictions(
                predictions, gam_refit_name, params_to_adjust=params_to_adjust
            )
 
        z_scores = calculate_z_score_transfer(
            adjusted, test_data, main_model.y_val, func_name
        )
    finally:
        del gam_refit_model
 
    return z_scores


# ============================================================================
# Evaluation Helper Functions
# ============================================================================

def get_transfer_predictions(main_model, gam_refit_path, test_data, train_data, transform=True, params_to_adjust=None,
                             adjustment_covariates=None):
    """
    Get site-adjusted predictions only (for evaluate_ml).
    
    Parameters:
    - main_model (Gamlss): Main GAMLSS model
    - gam_refit_path (str): Path to adjustment model
    - test_data (pandas.DataFrame): Test data
    - train_data (pandas.DataFrame): Training data
    - transform (bool): Whether to apply transformations
    - params_to_adjust (list, optional): Which parameters were adjusted.
        If None (default), read from the adjustment model (the parameters
        site_transfer actually adjusted).
    - adjustment_covariates : list of str or None, optional
        Column names in test_data used as covariates in the adj model.
        Example: ['field_strength']
        When None (default): uses scalar adjust_predictions (original behaviour).
        When set: uses per-subject adjust_predictions_covariate.
        Must match what was passed to site_transfer when fitting the adj model.

    Returns:
    - pandas.DataFrame: Adjusted predictions
    """

    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
 
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name  = gam_refit_model.model_name
 
    try:
        # The adjustment is defined on the response scale, so always predict
        # there, adjust, and only then move to the link scale if asked. (Passing
        # transform through used to feed link-scale values into the response-
        # scale adjustment, e.g. log(sigma) * exp(b0) instead of log(sigma*exp(b0)).)
        predictions = main_model.predict_all(test_data, train_data,
                                              transform=True)
 
        if adjustment_covariates:
            covariate_data = test_data[adjustment_covariates].reset_index(drop=True)
            adjusted = adjust_predictions_covariate(
                predictions, gam_refit_name, covariate_data, params_to_adjust
            )
        else:
            adjusted = adjust_predictions(
                predictions, gam_refit_name, params_to_adjust=params_to_adjust
            )

        if not transform:
            for col in adjusted.columns:
                if col.endswith('_pred'):
                    param = col[:-len('_pred')]
                    adjusted[col] = apply_link(
                        adjusted[col].values, find_link(main_model.model_name, param))
 
        return adjusted
    finally:
        del gam_refit_model

def get_transfer_predictions_and_zscores(main_model, gam_refit_path, test_data,
                                         train_data, func_name=None, transform=True, params_to_adjust=None,
                                         adjustment_covariates=None):
    """
    Get site-adjusted predictions AND z-scores (for evaluate).
    
    Parameters:
    - main_model (Gamlss): Main GAMLSS model
    - gam_refit_path (str): Path to adjustment model
    - test_data (pandas.DataFrame): Test data
    - train_data (pandas.DataFrame): Training data
    - func_name: not needed; leave it out (the model's own family is always used). Still accepted so that
        older code keeps working (a different family raises an error); passing it shows a FutureWarning
        and it will be removed in the next version.
    - transform (bool): Whether to apply transformations
    - params_to_adjust (list, optional): Which parameters were adjusted.
        If None (default), read from the adjustment model (the parameters
        site_transfer actually adjusted).
    - adjustment_covariates (list of str or None, optional): Column names in test_data used as covariates in the adj model.
        Example: ['field_strength']
        When None (default): uses scalar adjust_predictions (original behaviour).
        When set: uses per-subject adjust_predictions_covariate.
        Must match what was passed to site_transfer when fitting the adj model.

    Returns:
    - tuple: (adjusted_predictions DataFrame, z_scores array)
    """
    func_name = main_model._func_name(func_name)
    
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
 
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name  = gam_refit_model.model_name
 
    try:
        # Adjust and score on the response scale (see get_transfer_predictions);
        # only the returned predictions follow `transform`.
        predictions = main_model.predict_all(test_data, train_data,
                                              transform=True)
 
        if adjustment_covariates:
            covariate_data = test_data[adjustment_covariates].reset_index(drop=True)
            adjusted = adjust_predictions_covariate(
                predictions, gam_refit_name, covariate_data, params_to_adjust
            )
        else:
            adjusted = adjust_predictions(
                predictions, gam_refit_name, params_to_adjust=params_to_adjust
            )
 
        z_scores = calculate_z_score_transfer(
            adjusted, test_data, main_model.y_val, func_name
        )

        if not transform:
            adjusted = adjusted.copy()
            for col in adjusted.columns:
                if col.endswith('_pred'):
                    param = col[:-len('_pred')]
                    adjusted[col] = apply_link(
                        adjusted[col].values, find_link(main_model.model_name, param))

        return adjusted, z_scores
    finally:
        del gam_refit_model


# ============================================================================
# Sampling Strategy Functions
# ============================================================================

def stratified_age_sampling(data, sample_size, age_col='age', n_bins=10, random_state=42):
    """
    Sample data uniformly across age quantiles.
    
    Parameters:
    - data (pandas.DataFrame): DataFrame to sample from
    - sample_size (float or int): Fraction of data if 0 < sample_size < 1,
        or absolute number of samples if sample_size >= 1.
    - age_col (str): Name of age column
    - n_bins (int): Number of age bins to create (default=10)
    - random_state (int): Random seed for reproducibility
    
    Returns:
    - pandas.DataFrame: Sampled DataFrame with uniform age coverage
    """
    import numpy as np
    import pandas as pd
    
    data = data.copy()
    num_samples = _resolve_n_samples(data, sample_size)
    data['_pos_sampler_tmp'] = np.arange(len(data))   # positional bookkeeping (T17)

    # Adjust number of bins if we don't have enough samples
    n_bins = min(n_bins, num_samples, len(data))
    
    # Create age bins based on quantiles
    try:
        data['_age_bin_temp'] = pd.qcut(data[age_col], q=n_bins, labels=False, duplicates='drop')
    except ValueError:
        # If qcut fails (e.g., too many duplicates), fall back to cut
        data['_age_bin_temp'] = pd.cut(data[age_col], bins=n_bins, labels=False, duplicates='drop')
    # all ages identical: qcut puts every row in a NaN bin (0 bins, then a
    # division by zero); one bin is a plain random sample
    if data['_age_bin_temp'].isna().all():
        data['_age_bin_temp'] = 0
    
    # Calculate samples per bin
    unique_bins = data['_age_bin_temp'].nunique()
    samples_per_bin = num_samples // unique_bins
    remainder = num_samples % unique_bins
    
    # Sample from each bin
    sampled_dfs = []
    for bin_idx in sorted(data['_age_bin_temp'].unique()):
        bin_data = data[data['_age_bin_temp'] == bin_idx]
        
        # Add one extra sample to some bins to handle remainder
        n_from_bin = samples_per_bin + (1 if bin_idx < remainder else 0)
        n_from_bin = min(n_from_bin, len(bin_data))  # Don't sample more than available
        
        if len(bin_data) > 0 and n_from_bin > 0:
            sampled = bin_data.sample(n=n_from_bin, random_state=random_state + int(bin_idx))
            sampled_dfs.append(sampled)
    
    result = pd.concat(sampled_dfs)

    # If we still don't have enough samples (edge case), fill from remaining data.
    # FIX (T17): `~data.index.isin(result.index)` is LABEL based, so with a
    # duplicated index it evicts every row sharing a label with a selected row and
    # starves the top-up. Measured before the fix: requesting 130 of 200 returned 84.
    # Track positions instead.
    if len(result) < num_samples:
        remaining_needed = num_samples - len(result)
        avail_mask = np.ones(len(data), dtype=bool)
        avail_mask[result['_pos_sampler_tmp'].to_numpy()] = False
        available = data.iloc[avail_mask]
        if len(available) > 0:
            additional = available.sample(n=min(remaining_needed, len(available)),
                                          random_state=random_state)
            result = pd.concat([result, additional])

    return result.drop(columns=['_age_bin_temp', '_pos_sampler_tmp'])


def uniform_age_sampling(data, sample_size, age_col='age', jitter_range=2, random_state=42):
    """
    Sample data to achieve uniform coverage across age range.
    
    Parameters:
    - data (pandas.DataFrame): DataFrame to sample from
    - sample_size (float or int): Fraction of data if 0 < sample_size < 1,
        or absolute number of samples if sample_size >= 1.
    - age_col (str): Name of age column
    - jitter_range (int): Random jitter to add to indices (default=2)
    - random_state (int): Random seed for reproducibility
    
    Returns:
    - pandas.DataFrame: Sampled DataFrame with uniform age coverage
    """
    import numpy as np
    
    num_samples = _resolve_n_samples(data, sample_size)
    
    # Sort by age
    # FIX (T13): reset_index(drop=True) returned labels 0..n-1, which site_transfer
    # then saved as train_set_index - labels that look valid in the caller's frame
    # but point at the wrong rows. .iloc below is positional either way.
    data_sorted = data.sort_values(age_col)
    
    # Create evenly spaced indices
    indices = np.linspace(0, len(data_sorted) - 1, num_samples).astype(int)
    
    # Add small random jitter to avoid always picking exact same positions
    if jitter_range > 0:
        np.random.seed(random_state)
        jitter = np.random.randint(-jitter_range, jitter_range + 1, size=len(indices))
        indices = np.clip(indices + jitter, 0, len(data_sorted) - 1)
    
    # Remove duplicates that might occur after jitter
    indices = np.unique(indices)
    
    # If we lost samples due to deduplication, add more
    if len(indices) < num_samples:
        remaining_needed = num_samples - len(indices)
        all_indices = set(range(len(data_sorted)))
        available_indices = list(all_indices - set(indices))
        np.random.seed(random_state + 1)
        additional_indices = np.random.choice(available_indices, 
                                             size=min(remaining_needed, len(available_indices)), 
                                             replace=False)
        indices = np.concatenate([indices, additional_indices])
    
    return data_sorted.iloc[indices].copy()


def stratified_multifeature_sampling(data, sample_size, stratify_cols, age_col='age', 
                                     n_age_bins=5, random_state=42):
    """
    Sample data stratified by multiple features.
    
    Parameters:
    - data (pandas.DataFrame): DataFrame to sample from
    - sample_size (float or int): Fraction of data if 0 < sample_size < 1,
        or absolute number of samples if sample_size >= 1.
    - stratify_cols (list): List of column names to stratify by (must include age_col)
    - age_col (str): Name of age column (must be in stratify_cols)
    - n_age_bins (int): Number of bins for age stratification (default=5)
    - random_state (int): Random seed for reproducibility
    
    Returns:
    - pandas.DataFrame: Sampled DataFrame with good coverage across features
    """
    import pandas as pd
    import numpy as np
    
    if age_col not in stratify_cols:
        raise ValueError(f"age_col '{age_col}' must be in stratify_cols")
    missing = [c for c in stratify_cols if c not in data.columns]
    if missing:
        raise ValueError(f"stratify_cols {missing} are not columns of the data.")
    
    data_copy = data.copy()
    num_samples = _resolve_n_samples(data, sample_size)
    data_copy['_pos_sampler_tmp'] = np.arange(len(data_copy))   # positional (T17)

    # Create stratification variable
    strat_parts = []
    
    for col in stratify_cols:
        if col == age_col:
            # Bin age
            try:
                data_copy[f'_{col}_binned'] = pd.qcut(data_copy[col], q=n_age_bins, 
                                                       labels=False, duplicates='drop')
            except ValueError:
                data_copy[f'_{col}_binned'] = pd.cut(data_copy[col], bins=n_age_bins,
                                                      labels=False, duplicates='drop')
            strat_parts.append(data_copy[f'_{col}_binned'].astype(str))
        elif data_copy[col].dtype in ['float64', 'float32', 'int64', 'int32']:
            # Bin continuous variables
            try:
                data_copy[f'_{col}_binned'] = pd.qcut(data_copy[col], q=n_age_bins, 
                                                       labels=False, duplicates='drop')
            except ValueError:
                data_copy[f'_{col}_binned'] = pd.cut(data_copy[col], bins=n_age_bins,
                                                      labels=False, duplicates='drop')
            strat_parts.append(data_copy[f'_{col}_binned'].astype(str))
        else:
            # Use categorical variables directly
            strat_parts.append(data_copy[col].astype(str))
    
    # FIX (T11): was `'_'.join([s for s in strat_parts[0]])`, which joined EVERY
    # row's value of the first stratifier into one giant string and assigned that
    # same constant to every row - so the first column contributed nothing. With
    # the default stratify_cols=['age','sex'] this collapsed 10 strata to 2 and
    # stratified on sex alone. Measured: num_samples=1 returned 2 rows, not 10.
    data_copy['_strat_group'] = strat_parts[0]
    for i in range(1, len(strat_parts)):
        data_copy['_strat_group'] = data_copy['_strat_group'] + '_' + strat_parts[i]
    
    # Sample proportionally from each stratum
    sampled_dfs = []
    for group in data_copy['_strat_group'].unique():
        group_data = data_copy[data_copy['_strat_group'] == group]
        group_fraction = len(group_data) / len(data_copy)
        n_from_group = max(1, int(num_samples * group_fraction))
        n_from_group = min(n_from_group, len(group_data))
        
        if len(group_data) > 0 and n_from_group > 0:
            sampled = group_data.sample(n=n_from_group, random_state=random_state)
            sampled_dfs.append(sampled)
    
    result = pd.concat(sampled_dfs) if sampled_dfs else data_copy.iloc[:0].copy()
    
    # If we didn't get enough samples, add more from largest groups.
    # FIX (T17): label-based isin starves the top-up on a duplicated index.
    if len(result) < num_samples:
        remaining = num_samples - len(result)
        avail_mask = np.ones(len(data_copy), dtype=bool)
        avail_mask[result['_pos_sampler_tmp'].to_numpy()] = False
        available = data_copy.iloc[avail_mask]
        if len(available) > 0:
            additional = available.sample(n=min(remaining, len(available)),
                                          random_state=random_state)
            result = pd.concat([result, additional])
    
    # Remove helper columns
    cols_to_drop = [c for c in result.columns if c.startswith('_')]
    result = result.drop(columns=cols_to_drop)
    
    return result


def random_sampling(data, sample_size, random_state=42):
    """
    Simple random sampling (baseline strategy).
    
    Parameters:
    - data (pandas.DataFrame): DataFrame to sample from
    - sample_size (float or int): Fraction of data if 0 < sample_size < 1,
        or absolute number of samples if sample_size >= 1.
    - random_state (int): Random seed for reproducibility
    
    Returns:
    - pandas.DataFrame: Randomly sampled DataFrame
    """
    num_samples = _resolve_n_samples(data, sample_size)
    return data.sample(n=num_samples, random_state=random_state)


def _apply_sampling_strategy(data, sample_size, strategy, sampling_params):
    """
    Internal function to apply the selected sampling strategy.
    
    Parameters:
    - data (pandas.DataFrame): Data to sample from
    - sample_size (float or int): Fraction of data if 0 < sample_size < 1,
        or absolute number of samples if sample_size >= 1.
    - strategy (str): Sampling strategy name
    - sampling_params (dict or None): Parameters for the sampling strategy
    
    Returns:
    - pandas.DataFrame: Sampled data
    """
    # FIX (T19): `**None` is a TypeError. site_transfer and multisite_transfer
    # normalise this upstream, so it only bit direct calls to the helper.
    if sampling_params is None:
        sampling_params = {}

    if strategy == 'random':
        return random_sampling(data, sample_size, **sampling_params)
    elif strategy == 'stratified_age':
        return stratified_age_sampling(data, sample_size, **sampling_params)
    elif strategy == 'uniform_age':
        return uniform_age_sampling(data, sample_size, **sampling_params)
    elif strategy == 'stratified_multi':
        return stratified_multifeature_sampling(data, sample_size, **sampling_params)
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}. "
                        f"Choose from: 'random', 'stratified_age', 'uniform_age', 'stratified_multi'")