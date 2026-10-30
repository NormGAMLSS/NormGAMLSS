"""Quick checks of the main features on simulated data with a known truth.

Each test fits small models only, so the whole file runs in a few minutes. The
full regression suite (all families, pipelines, tutorial) is run separately
before a release.
"""
import gc
import io
import re
import sys
import warnings
import contextlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

from normgamlss import Gamlss
from normgamlss import model_utils as mu_
from normgamlss import site_transfer_utils as stu

from conftest import MODEL_CODE, X_VALS, SITES, SITE_EFFECT, simulate


def r_exists(name):
    return bool(ro.r(f"exists('{name}')")[0])


def fit(name, train, code=MODEL_CODE, x_vals=X_VALS):
    g = Gamlss(name, x_vals, "y")
    with contextlib.redirect_stdout(io.StringIO()):
        g.fit(code, train)
    return g


# ── fit, predict, z-scores, centiles ──────────────────────────────────────────
def test_predict_all_recovers_truth(fitted, train, test_data):
    pred = fitted.predict_all(test_data, train)
    assert list(pred.columns) == ["mu_pred", "sigma_pred"]
    sigma_true = np.exp(-2.3 + 0.008 * test_data["age"].values)
    assert np.allclose(pred["sigma_pred"].values, sigma_true, rtol=0.25)


def test_z_scores_are_standard_normal(fitted, train, test_data):
    z = np.asarray(fitted.z_score(test_data, train), float)
    assert len(z) == len(test_data) and np.isfinite(z).all()
    assert abs(z.mean()) < 0.2 and 0.8 < z.std() < 1.2


def test_centiles_are_ordered(fitted, train, test_data):
    c = fitted.centiles(test_data, train, centiles=[3, 50, 97])
    c = np.asarray(c, float)
    assert c.shape[0] == len(test_data)
    assert (np.diff(c, axis=1) > 0).all()


def test_missing_predictor_gives_nan_row(fitted, train, test_data):
    t = test_data.head(10).copy()
    t.loc[t.index[0], "age"] = np.nan
    with pytest.warns(UserWarning, match="missing values"):
        pred = fitted.predict_all(t, train)
    assert pred.iloc[0].isna().all() and pred.iloc[1:].notna().all().all()


# ── save / load / slim export ─────────────────────────────────────────────────
def test_save_load_round_trip(fitted, train, test_data, tmp_path, quiet):
    path = str(tmp_path / "model.rds")
    fitted.save_model(path)
    loaded = Gamlss.load_model(path)
    assert np.array_equal(np.asarray(fitted.z_score(test_data, train)),
                          np.asarray(loaded.z_score(test_data, train)))


def test_slim_model_predicts_without_training_data(fitted, train, test_data, tmp_path, quiet):
    path = str(tmp_path / "slim.rds")
    fitted.export_slim(train, path)
    slim = Gamlss.load_model(path)
    z_full = np.asarray(fitted.z_score(test_data, train), float)
    z_slim = np.asarray(slim.z_score(test_data, None), float)
    assert np.max(np.abs(z_full - z_slim)) < 1e-3


# ── checks before fitting ─────────────────────────────────────────────────────
def test_x_vals_typo_is_reported(train):
    with pytest.raises(ValueError, match="not a column"):
        fit("ci_typo", train, x_vals=["age", "sex", "site", "eulr_no"])


def test_formula_variable_missing_from_x_vals_is_reported(train):
    with pytest.raises(ValueError, match="not in x_vals"):
        fit("ci_notx", train, x_vals=["age", "sex", "site"])


def test_r_syntax_error_is_reported_and_leaves_nothing(train):
    with pytest.raises(ValueError, match="R cannot parse"):
        fit("ci_syntax", train, code=MODEL_CODE.replace("sigma.formula = ~ pb(age)", "sigma.formula = ~ pb(age))"))
    assert not r_exists("ci_syntax_traindata")


def test_failed_fit_leaves_no_data_copy(train):
    with pytest.raises(Exception):
        fit("ci_fail", train, code=MODEL_CODE.replace("family = NO()", "family = NOPE()"))
    assert not r_exists("ci_fail_traindata")


def test_model_code_with_two_gamlss_calls(train):
    """a start model, then the final model started from it: the whole code runs"""
    code = "m0_tmp <- gamlss(y ~ pb(age), family = NO(), trace = FALSE)\n" + \
        MODEL_CODE.replace("trace = FALSE", "start.from = m0_tmp, trace = FALSE")
    g = fit("ci_two", train, code=code)
    assert "pb(age)" in list(ro.r("names(coef(ci_two, 'sigma'))"))
    assert not r_exists("ci_two_traindata")


# ── pipelines ─────────────────────────────────────────────────────────────────
def create_model_func(model_name, x_vals, y_val, mu_formula, sigma_formula, nu_formula, tau_formula):
    def model_func(data):
        g = Gamlss(model_name, x_vals, y_val)
        g.fit(f"""model <- gamlss(y ~ {mu_formula}, sigma.formula = ~ {sigma_formula},
                  family = NO(), method = RS(20), trace = FALSE)""", data)
        return g
    return model_func


FORMULAS = [dict(mu_formula="pb(age) + as.factor(sex)", sigma_formula="1", nu_formula="1", tau_formula="1"),
            dict(mu_formula="pb(age) + as.factor(sex) + euler_no", sigma_formula="pb(age)", nu_formula="1", tau_formula="1")]


def test_multiple_formula_pipeline_prefers_true_model(train, tmp_path, quiet):
    """formula2 has the true terms (euler_no, sigma changing with age): it wins for both outcomes"""
    tr = train.assign(y2=train["y"] * 1.1)
    comparison = mu_.run_multiple_formula_models(create_model_func, ["y", "y2"], tr, FORMULAS, x_vals=X_VALS,
                                                 main_folder=str(tmp_path / "mf"), save_log=False,
                                                 use_multiprocessing=False)[0]
    assert list(comparison["y_val"]) == ["y", "y2"]
    assert comparison["best_formula_AIC"].str.startswith("formula2").all()


def test_failed_first_formula_is_never_the_best(train, tmp_path, quiet):
    """formula1 fails while fitting (typo in the smoother name): the best one is chosen among the others"""
    formulas = [dict(FORMULAS[0], mu_formula="pbb(age) + as.factor(sex)"), FORMULAS[1], FORMULAS[0]]
    comparison = mu_.run_multiple_formula_models(create_model_func, ["y"], train, formulas, x_vals=X_VALS,
                                                 main_folder=str(tmp_path / "mf_fail"), save_log=False,
                                                 use_multiprocessing=False)[0]
    assert comparison["formula1_AIC"].isna().all()
    assert comparison["best_formula_AIC"].str.startswith("formula2").all()


def test_pipeline_checks_every_model_before_fitting(train, tmp_path):
    bad = [FORMULAS[0], dict(FORMULAS[0], sigma_formula="pb(age))")]
    with pytest.raises(ValueError, match="Nothing was fitted"):
        mu_.run_multiple_formula_models(create_model_func, ["y"], train, bad, x_vals=X_VALS,
                                        main_folder=str(tmp_path / "mf_bad"), save_log=False, use_multiprocessing=False)


def test_permutation_p_value_leaves_out_failed_permutations(train, tmp_path, quiet):
    """one permuted fit fails while fitting: it is left out of the null and counted, not taken as 'not exceeding'"""
    first_seed = int(np.random.default_rng(0).choice(100000000, size=4, replace=False)[0])   # as the package draws them

    def failing_model_func(model_name, x_vals, y_val, mu_formula, sigma_formula, nu_formula, tau_formula):
        stop = 'stop("planned failure")\n' if model_name == f"model_{y_val}_target_perm_{first_seed}" else ""
        def model_func(data):
            g = Gamlss(model_name, x_vals, y_val)
            g.fit(stop + f"""model <- gamlss(y ~ {mu_formula}, sigma.formula = ~ {sigma_formula},
                  family = NO(), method = RS(20), trace = FALSE)""", data)
            return g
        return model_func

    tr = train.assign(noise=np.random.default_rng(7).normal(size=len(train)))
    args = (["y"], tr, ["noise"], dict(FORMULAS[0], mu_formula="pb(age)"), dict(FORMULAS[0], mu_formula="pb(age) + noise"))
    kw = dict(x_vals=["age"], n_permutations=4, random_seed=0, save_log=False, use_multiprocessing=False)
    full = mu_.run_models_with_permutation(create_model_func, *args, main_folder=str(tmp_path / "p_ok"), **kw).iloc[0]
    one_failed = mu_.run_models_with_permutation(failing_model_func, *args, main_folder=str(tmp_path / "p_fail"), **kw).iloc[0]
    assert full["Failed permutations"] == 0 and one_failed["Failed permutations"] == 1
    assert np.array_equal(one_failed["Permuted AIC_diff"], full["Permuted AIC_diff"][1:])
    perm = np.asarray(full["Permuted AIC_diff"][1:])          # the 3 permutations that fitted
    expected = (1 + np.sum(perm >= full["Unshuffled AIC_diff"])) / (1 + len(perm))   # p = (1 + k) / (1 + n)
    assert one_failed["P-value (AIC)"] == pytest.approx(expected)


# ── site adjustment and site transfer ─────────────────────────────────────────
def test_site_adjusted_data_removes_site_effect(fitted, test_data, quiet):
    adjusted = fitted.create_site_adjusted_data(test_data, "S3")
    change = (adjusted["y_adjusted"] - test_data["y"]).groupby(test_data["site"]).mean()
    truth = pd.Series({s: -SITE_EFFECT[s] for s in SITES})
    assert np.allclose(change[truth.index].values, truth.values, atol=0.05)


def test_site_transfer_to_new_site(fitted, train, tmp_path, quiet):
    path = str(tmp_path / "main.rds")
    fitted.save_model(path)
    new = simulate(200, seed=3, sites=["NEW"], site_effect={"NEW": 0.4})
    result = stu.site_transfer(path, train, new, "NEW", "S3", 40, "y", X_VALS, iterations=20,
                               save_folder=str(tmp_path / "st"))
    refit, used = result[4], result[3]
    hold = new[~new.index.isin(used)].assign(site="S3")
    z = np.asarray(stu.z_score_transfer(fitted, refit, hold, train), float)
    assert abs(np.nanmean(z)) < 0.4          # without the transfer the mean z is about +3


# ── memory clean-up ───────────────────────────────────────────────────────────
def test_dropping_a_model_removes_it_from_r(train):
    g = fit("ci_drop", train, code=MODEL_CODE.replace("RS(50)", "RS(10)"))
    assert r_exists("ci_drop")
    del g
    gc.collect()
    assert not r_exists("ci_drop")


# ── the rename (gamlss_python -> normgamlss) and func_name ────────────────────
def test_version_matches_pyproject():
    import normgamlss
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert normgamlss.__version__ == re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)


def test_old_package_name_still_works():
    """import gamlss_python (and its modules) still works, with a FutureWarning, and gives the same objects"""
    code = ("import warnings; warnings.simplefilter('always')\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    import gamlss_python, gamlss_python.gamlss_main as old\n"
            "import normgamlss.gamlss_main as new\n"
            "print(any(issubclass(x.category, FutureWarning) and 'renamed' in str(x.message) for x in w), old.Gamlss is new.Gamlss)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.split()[-2:] == ["True", "True"], out.stdout + out.stderr


def test_func_name_is_not_needed(fitted, train, test_data):
    """leaving func_name out uses the model's family (no warning); passing it warns, gives the same z;
    another family still raises"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        z = np.asarray(fitted.z_score(test_data, train), float)
    with pytest.warns(FutureWarning, match="func_name is no longer needed"):
        z_passed = np.asarray(fitted.z_score(test_data, train, func_name="NO"), float)
    assert np.array_equal(z, z_passed, equal_nan=True)
    with pytest.raises(ValueError, match="does not match the model's family"), pytest.warns(FutureWarning):
        fitted.z_score(test_data, train, func_name="SHASH")


def test_leaving_out_func_name_keeps_saved_pipeline_results(train, test_data, tmp_path, quiet):
    """saved pipeline results made with func_name are used again when it is left out"""
    kw = dict(x_vals=X_VALS, main_folder=str(tmp_path / "mf_cache"), save_log=False, use_multiprocessing=False,
              eval_data=test_data)
    with pytest.warns(FutureWarning, match="func_name is no longer needed"):
        first = mu_.run_multiple_formula_models(create_model_func, ["y"], train, FORMULAS[:1], func_name="NO", **kw)[0]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        again = mu_.run_multiple_formula_models(create_model_func, ["y"], train, FORMULAS[:1], **kw)[0]
    assert not [x for x in w if "computed again" in str(x.message)]
    pd.testing.assert_frame_equal(first, again)
