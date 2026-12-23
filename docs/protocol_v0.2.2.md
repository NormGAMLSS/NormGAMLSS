# Protocol: fitting, evaluating and transferring a normative model (v0.2.2)

```{note}
This is the full protocol of Sharma et al. (2026), [Conditional brain charts trace prognostic cortical deviation in mild cognitive impairment to medial temporal atrophy](https://arxiv.org/abs/2610.21660), for NormGAMLSS release v0.2.2 (`pip install normgamlss==0.2.2`). It is kept unchanged at this address; a later version of the protocol would get its own page. References to "the paper" refer to that article. For the general, step-by-step use of each function, see the tutorial pages, for example [Fitting models](notebooks/fitting_models), [Model evaluation](notebooks/model_evaluation), [Centiles plotting](notebooks/centiles_plotting) and [Multisite transfer](notebooks/multisite_transfer).
```

## Purpose and scope

This protocol demonstrates a typical normative-modelling workflow using the NormGAMLSS wrapper: how to specify and compare reference models, analyse their fit, obtain individual deviation scores and centiles, visualize trajectories, save a fitted model, and transfer it to new sites.

The procedure applies to any continuous outcome and any site structure; the paper's data serve only as the worked example. In the example, the outcome is FreeSurfer's `EstimatedTotalIntraCranialVol` (eTIV), in mm<sup>3</sup>, and age, sex, and site are the predictors.

Use the Python/R environment supplied with the wrapper and follow its installation instructions ([NormGAMLSS repository](https://github.com/NormGAMLSS/NormGAMLSS)). Python, R, `rpy2`, and the R GAMLSS packages must all come from that one environment. The example uses the data from the paper and assumes that they are already preprocessed. Readers without access to these data can create a synthetic data set with the same columns, `python docs/example_data/make_example_data.py path/to/data` in the wrapper's repository, and run every step on it. The Python package is imported as `normgamlss`. NormGAMLSS (Python package `normgamlss`), software implementation and usage documentation: https://github.com/NormGAMLSS/NormGAMLSS (documentation: https://normgamlss.github.io/NormGAMLSS/); release v0.2.2.

## Procedure

**Step 1. Load the prepared data**

Import the wrapper and set the settings block, which holds every data-specific choice; adapt it to your data, and the rest of the code runs unchanged. The extraction from `aseg.stats` reads an existing measurement; it does not perform image preprocessing. If the numeric outcome is already present, the extraction function is not needed.

```python
import csv
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rpy2.robjects as ro

from normgamlss.gamlss_main import Gamlss
from normgamlss.model_utils import compare_models_and_save
from normgamlss.site_transfer_utils import site_transfer, z_score_transfer
```

The settings block below is the only place that refers to the example data.

```python
# ---- Settings: every data-specific choice -------------------------------
data_dir = Path("path/to/data")
reference_file = "reference.csv"     # training sites
new_site_file = "new_site.csv"       # sites to transfer to (Steps 10-11)
out_dir = Path("gamlss_example")
columns = {                          # name used below: column name in your files
    "subject_id": "subject_id",
    "age": "age",
    "sex": "sex",
    "site": "site",
    "diagnosis": "diagnosis",        # needed in the new-site table only
}
freesurfer_dir = "freesurfer_dir"    # per-subject FreeSurfer folder; used only
                                     # if the outcome column is missing
y_val = "EstimatedTotalIntraCranialVol"   # outcome: eTIV in mm^3
y_scale = 1e-5                       # rescaling, as in the paper (see below)
reference_label = "CN"               # set to the label your data uses
                                     # for the healthy group
x_vals = ["age", "sex", "site"]
family = "SHASH"
calibration_size = 0.2               # fraction of each new site's healthy
                                     # individuals, as in the paper
transfer_cycles = 200                # RS cycles of the adjustment model,
                                     # as in the paper
# ---------------------------------------------------------------------------
out_dir.mkdir(exist_ok=True)

def read_etiv(subject_dir):
    stats_file = Path(subject_dir) / "stats" / "aseg.stats"
    with stats_file.open() as stream:
        for line in stream:
            if line.startswith("# Measure "):
                fields = next(csv.reader([line[len("# Measure "):]]))
                if fields[0].strip() == y_val:
                    return float(fields[3])
    raise ValueError(f"eTIV not found in {stats_file}")
```

Record the software versions next to the results. GAMLSS fits can change between package versions, so this record is part of the result. Also note the wrapper's release tag or commit ([NormGAMLSS repository](https://github.com/NormGAMLSS/NormGAMLSS)).

```python
versions = {
    "python": platform.python_version(),
    "R": ro.r("R.version.string")[0],
    "rpy2": version("rpy2"),
    "gamlss (R)": ro.r('as.character(packageVersion("gamlss"))')[0],
    "gamlss.dist (R)": ro.r('as.character(packageVersion("gamlss.dist"))')[0],
    "wrapper": version("normgamlss"),
}
pd.Series(versions, name="version").to_csv(out_dir / "software_versions.csv")
```

Then read the prepared tables, rename their columns to the names used below, and retain the identifiers alongside the model inputs. The new-site table also keeps its diagnosis column, which the transfer in Steps 10 and 11 needs. The checks below detect incomplete inputs rather than implement a quality-control or diagnostic-selection policy.

```python
def load_prepared_table(filename, extra_columns=()):
    data = pd.read_csv(data_dir / filename)
    data = data.rename(columns={v: k for k, v in columns.items()})
    if y_val not in data:
        data[y_val] = data[freesurfer_dir].map(read_etiv)
    data = data[["subject_id", *x_vals, y_val, *extra_columns]].copy()
    assert not data.isna().any().any(), "Incomplete model inputs"
    assert data["subject_id"].is_unique, "Use a grouped split"

    data["age"] = pd.to_numeric(data["age"])
    data[y_val] = pd.to_numeric(data[y_val])
    assert np.isfinite(data[["age", y_val]].to_numpy()).all()
    assert (data[y_val] > 0).all()
    data[y_val] = data[y_val] * y_scale

    data["sex"] = data["sex"].astype(str)
    data["site"] = data["site"].astype(str)
    return data.reset_index(drop=True)

reference = load_prepared_table(reference_file)
external = load_prepared_table(new_site_file, extra_columns=["diagnosis"])
assert not set(reference.subject_id) & set(external.subject_id)
```

The outcome is rescaled by 10<sup>−5</sup> (eTIV in units of 10<sup>5</sup> mm<sup>3</sup>), as in the paper. The rescaling is required: with eTIV in mm<sup>3</sup> (values around 1.5 × 10<sup>6</sup>), the site random intercepts estimated by `re()` collapse to zero without any warning, so the model silently ignores site differences. Model-scale outputs (predicted parameters, centiles) are in units of 10<sup>5</sup> mm<sup>3</sup>; divide by `y_scale` to return to mm<sup>3</sup>. Percentiles and z-scores do not depend on the unit.

The site labels are used in saved adjustment-model names (Step 10). For a portable example, assign self-set identifiers while retaining the original labels. This mapping must be reused when applying the saved reference model, so that site coding is consistent in training and prediction.

```python
labels = sorted(set(reference.site) | set(external.site))
site_codes = {label: f"s{i:04d}" for i, label in enumerate(labels)}
for data in (reference, external):
    data["site_label"] = data["site"]
    data["site"] = data["site"].map(site_codes)
pd.DataFrame({"site_label": labels,
              "site": [site_codes[s] for s in labels]}).to_csv(
    out_dir / "site_codes.csv", index=False)
```

**Step 2. Separate fitting, evaluation, and external data**

In this example, we reserve 20% of the prepared reference data within each site for evaluation on known sites. The other 80% supplies the fitting data for all candidate models. The external table remains separate and will be used for transfer. The proportions are illustrative and are not a requirement of the code.

```python
fit_data = reference.groupby("site", group_keys=False).sample(
    frac=0.8, random_state=42)
known_test = reference.drop(index=fit_data.index)
fit_data = fit_data.reset_index(drop=True)
known_test = known_test.reset_index(drop=True)
assert set(known_test.site) == set(fit_data.site)
assert not set(fit_data.subject_id) & set(known_test.subject_id)

for name, data in [("fit", fit_data), ("known_test", known_test)]:
    data.to_csv(out_dir / f"{name}_data.csv", index=False)
```

Ensure that each site has sufficient observations for fitting and held-out evaluation. Additionally, the evaluation individuals' age and sex distributions should be represented in the fitting data. During the final evaluation, do not use the held-out scores to repeatedly tune the reference model. A separate validation subset can be used when more extensive model selection is necessary.

**Step 3. Specify the distributional model**

For individual *i* with rescaled outcome *Y*<sub>*i*</sub> (eTIV in units of 10<sup>5</sup> mm<sup>3</sup>), define the conditional reference distribution as

*Y*<sub>*i*</sub> ∣ ***x***<sub>*i*</sub>, *s*<sub>*i*</sub> ∼ SHASH(*μ*<sub>*i*</sub>, *σ*<sub>*i*</sub>, *ν*<sub>*i*</sub>, *τ*<sub>*i*</sub>).&emsp;(1)

The specification has smooth age effects on location and, optionally, scale; a categorical sex effect on location; and site random intercepts on location and scale. Its link-scale structure is

*μ*<sub>*i*</sub> = *β*<sub>*μ*,0</sub> + *f*<sub>*μ*</sub>(age<sub>*i*</sub>) + ***x***<sub>sex,*i*</sub><sup>T</sup>***β***<sub>*μ*</sub> + *b*<sub>*μ*,*s*(*i*)</sub>,&emsp;(2)

log *σ*<sub>*i*</sub> = *β*<sub>*σ*,0</sub> + *f*<sub>*σ*</sub>(age<sub>*i*</sub>) + *b*<sub>*σ*,*s*(*i*)</sub>,&emsp;(3)

log *ν*<sub>*i*</sub> = *β*<sub>*ν*,0</sub>,&ensp;&ensp;log *τ*<sub>*i*</sub> = *β*<sub>*τ*,0</sub>.&emsp;(4)

Here `pb(age)` denotes a penalized spline and `re(random=~1|site)` specifies a random intercept. The simpler candidate omits *f*<sub>*σ*</sub>. This example uses R's `SHASH`, whose default links are identity for *μ* and log for *σ*, *ν*, and *τ*. Its shape parameters govern the left and right tails. The specified distribution determines the available parameterization (R package gamlss.dist, https://cran.r-project.org/package=gamlss.dist; see `SHASH` in its reference manual).

**Step 4. Fit and compare candidate models**

The wrapper accepts a GAMLSS model specification, written in R, through the method `fit`. The symbols `model` and `y` in this specification are replaced by the model name and selected outcome. The following factory creates uniquely named models for the two candidate scale formulas.

```python
def make_candidate(model_name, sigma_formula):
    def fit_candidate(data):
        candidate = Gamlss(model_name, x_vals, y_val)
        candidate.fit(r_code=f"""
            model <- gamlss(
                y ~ pb(age) + as.factor(sex) + re(random=~1|site),
                sigma.formula = {sigma_formula},
                nu.formula = ~ 1,
                tau.formula = ~ 1,
                family = {family}(),
                method = RS(50)
            )
        """, data=data)
        return candidate
    return fit_candidate

site_scale = make_candidate("etiv_site_scale", "~ re(random=~1|site)")
age_scale = make_candidate("etiv_age_scale", "~ pb(age) + re(random=~1|site)")
```

Then, compare the candidates on the same fitting observations and save both models. Use convergence and diagnostic scores as prerequisites for the model selection (if no candidate converges, see Troubleshooting). In this example, the converged candidate with the lowest AIC is selected; BIC is also retained. The wrapper offers such diagnostic scores by default.

```python
comparison, summary = compare_models_and_save(
    site_scale, age_scale, data=fit_data, save_models=True, save_dir=str(out_dir)
)
comparison.to_csv(out_dir / "candidate_models.csv")
eligible = comparison.loc[comparison["Converged"].eq(True)]
eligible = eligible.dropna(subset=["AIC", "BIC"])
if eligible.empty:
    raise RuntimeError("No converged candidate model")
selected_name = eligible["AIC"].idxmin()
model = Gamlss.load_model(str(out_dir / f"{selected_name}.rds"))
```

**Step 5. Inspect the fitted reference model**

```python
model.plot_diagnostics()
```

Use the diagnostic plots to compare normalized quantile residuals against the fitted values and observation order, their density, and their normal Q–Q plot. Under an adequate continuous reference model, these residuals should be approximately standard normal without systematic covariate-dependent patterns. Tails are especially relevant when interpreting extreme centiles. If the fitted distribution is inadequate, revise the candidate specification using fitting or validation data and document the change. Convergence alone is insufficient.

**Step 6. Obtain individual predictions and deviation scores**

Predict the available distributional parameters on the response scale with `transform=True`. Next, compute the percentile and normalized deviation score of each observed value. For fitted conditional CDF *F̂*<sub>*i*</sub>,

*p*<sub>*i*</sub> = *F̂*<sub>*i*</sub>(*y*<sub>*i*</sub>),&ensp;&ensp;*z*<sub>*i*</sub> = Φ<sup>−1</sup>(*p*<sub>*i*</sub>),&ensp;&ensp;*c*<sub>*i*</sub>(*q*) = *F̂*<sub>*i*</sub><sup>−1</sup>(*q*/100),&emsp;(5)

where Φ is the standard normal CDF and *c*<sub>*i*</sub>(*q*) is the *q*<sup>th</sup> centile. Centile positions are reported on the 0–100 scale. For numerical stability, the z-score implementation clips *p*<sub>*i*</sub> to [10<sup>−6</sup>, 1 − 10<sup>−6</sup>], so that |*z*<sub>*i*</sub>| ≤ 4.753.

```python
parameters = model.predict_all(known_test, fit_data, transform=True)
percentiles = model.get_centile_position(
    known_test, fit_data, mode="individual"
)
z_scores = model.z_score(known_test, fit_data)

scores = known_test[["subject_id", "site_label", "age", "sex", y_val]].reset_index(drop=True)
scores = pd.concat([scores, parameters.reset_index(drop=True)], axis=1)
scores["percentile"] = np.asarray(percentiles).ravel()
scores["z_score"] = z_scores
scores.to_csv(out_dir / "known_site_scores.csv", index=False)
```

**Step 7. Evaluate held-out predictions**

The distributional evaluation and point-prediction evaluation provide complementary information (Table 1). The helper below calls both. All individuals in this prepared reference example are explicitly treated as eligible reference individuals. When a held-out sample mixes healthy individuals and patients, pass their status instead. Every row must carry one: a missing status (NaN or None) stops the evaluation with an error, because a missing diagnosis is not a healthy one and counting it as healthy could put patients into the evaluation without notice. Label or remove such rows first, and pass `treat_missing_as_healthy=True` only if a missing status truly means healthy in your data. Set `handle_outliers=False` to obtain the uncensored average log density. Otherwise, the default outlier-handling option replaces selected extreme-observation log densities and changes the interpretation of that score.

```python
def evaluate_sample(model, sample, adjustment_path=None):
    options = {"affected": np.zeros(len(sample), dtype=int)}
    if adjustment_path is not None:
        options.update(use_transfer=True, gam_refit_path=adjustment_path)
    distribution = model.evaluate(
        sample, fit_data, handle_outliers=False, **options
    )
    point = model.evaluate_ml(sample, fit_data, **options)
    distribution = distribution.assign(Category="Distribution")
    point = point.assign(Category="Point prediction")
    return pd.concat([distribution, point], ignore_index=True)

overall = evaluate_sample(model, known_test)
overall.to_csv(out_dir / "known_site_metrics.csv", index=False)
min_site_n = 10   # illustrative; see text
by_site = pd.concat([
    evaluate_sample(model, sample).assign(site=site, n=len(sample))
    for site, sample in known_test.groupby("site")
    if len(sample) >= min_site_n
], ignore_index=True)
by_site.to_csv(out_dir / "known_site_metrics_by_site.csv", index=False)
```

**Table 1. Evaluation outputs and their intended interpretation.** Point metrics use the predicted location parameter; distributional adequacy requires more than accurate point predictions.

| Output | Interpretation |
|---|---|
| Z-score mean, SD | Values near 0 and 1 support reference-sample calibration. |
| Skewness, Kurtosis | Summaries of Z-score asymmetry and excess kurtosis; normal-reference targets are 0 and 0. |
| Logarithmic score | Mean predictive log density; higher is preferable for the same outcome, units, and evaluation observations. |
| Normality statistic | Shapiro–Wilk or Anderson–Darling statistic depending on sample size; interpret according to the test used. This output is not a *P* value. |
| MAE, MSE, RMSE, MAPE | Error summaries for the wrapper's `mu_pred` point estimate; smaller is preferable. |
| *R*<sup>2</sup> and mean error | Explained point-prediction variation and signed bias. Higher *R*<sup>2</sup> and bias near 0 are desirable. |

Then, assess site-specific calibration as well as the pooled summaries. Distributional evaluation requires enough held-out observations to estimate the reported statistics; small-site summaries, especially tail estimates, can be unstable otherwise. The code therefore skips sites with fewer than `min_site_n` held-out individuals. Below three individuals the normality test fails with an error, and below four the kurtosis is undefined; the threshold of ten is an illustrative choice. A combined `evaluate_detailed` interface is available in case a single table including information criteria is preferred. The information criteria also describe the fitted model, not the predictive performance on held-out individuals.

**Step 8. Calculate and plot centile curves**

Now, fix sex and a reference site, vary age within the observed support range, and obtain conditional centiles. We choose the largest fitting site as a reproducible reference site and pass it explicitly. If no site is given, the plotting method holds each covariate that is not on the x-axis at the most frequent value (or, for continuous covariates, the mean) of the data passed for plotting.

```python
reference_site = fit_data.site.value_counts().idxmax()
plot_sex = fit_data.sex.mode().iloc[0]
plot_data = known_test.loc[known_test.sex.eq(plot_sex)].copy()
centile_levels = [3, 10, 25, 50, 75, 90, 97]
grid = pd.DataFrame({
    "age": np.linspace(plot_data.age.min(), plot_data.age.max(), 200),
    "sex": plot_sex, "site": reference_site,
})
curves = model.centiles(grid, fit_data, centiles=centile_levels)
pd.concat([grid, pd.DataFrame(np.asarray(curves) / y_scale, columns=[
        f"centile_{c}_mm3" for c in centile_levels
    ])], axis=1).to_csv(out_dir / "reference_centiles.csv", index=False)
```

The wrapper can plot observations from known sites alongside the reference-site curves. Setting `site_correction=True` moves each observation from its own site to the reference site, using the site random effects of every distribution parameter. When site enters only the location parameter with an identity link, as in the paper's model, this is a shift by the difference between the two site intercepts. When site also enters the scale, as in this example, each observation keeps its centile and is placed at that centile of the reference site's distribution; this needs each individual's predicted distribution, so `create_site_adjusted_data` is given the fitting table (`model_train_data`) when it is applied to other data. This correction is only for plotting and therefore separate from the scores calculated above and from transfer to new sites.

```python
adjusted = model.create_site_adjusted_data(
    plot_data, reference_site=reference_site, model_train_data=fit_data)
adjusted.to_csv(out_dir / "site_adjusted_plot_data.csv", index=False)
model.plot_centiles(
    plot_data, fit_data, centiles=centile_levels,
    additional_global_vars={"sex": plot_sex, "site": reference_site},
    plot_all_data=True, site_correction=True,
    save_image=str(out_dir), file_name="reference_centiles"
)
model.plot_z_scores(
    known_test, fit_data,
    save_image=str(out_dir), file_name="known_site_z_scores"
)
```

The correction uses random site effects (`re()`); a site entered as a fixed factor is not corrected, and the method then warns and returns the unadjusted outcome. Additionally, retain the original outcome column for statistical scoring. The plotted curves refer to the declared sex and site, and their y-axis is on the model scale (10<sup>5</sup> mm<sup>3</sup>).

**Step 9. Save and reuse the reference model**

Save the selected model and retain its exact fitting data, site-code mapping, family, and covariate definitions. The wrapper's prediction methods require the fitting table as well as the saved R model; a data-free copy for sharing, written with `export_slim`, predicts without it but does not support the diagnostics. Use the `load_model` method to restore it. `load_model` recovers the model name and the predictors from the saved R object, reading the predictors from the formulas of all four distribution parameters.

```python
reference_path = str(out_dir / "reference_model.rds")
model.save_model(reference_path)
del model
model = Gamlss.load_model(reference_path)
reloaded = model.predict_all(known_test, fit_data, transform=True)
np.testing.assert_allclose(parameters.to_numpy(), reloaded.to_numpy())
```

**Step 10. Calibrate the model for unseen sites**

The new sites are not part of the reference model. Site transfer keeps the reference model unchanged and calibrates it to each new site with a small sample of that site's healthy individuals. Their observations are first predicted as if they came from a *proxy* site, i.e. a site of the fitting data. A small adjustment model, with the reference predictions as offsets, then estimates one intercept per distribution parameter (*μ*, *σ*, *ν*, *τ* by default) on the link scale. Because site enters the reference model only through random intercepts, these intercepts absorb the proxy site's own offset, and the proxy is therefore a placeholder. This holds only when every parameter that carries a site effect is adjusted. In the example, site enters *μ* and *σ* (in the paper's model, *μ* only); the default adjusts all four parameters, but with `params_to_adjust=['mu']` the proxy's *σ* offset would remain and the results would depend on the proxy. Here the reference site of Step 8 is used.

Only healthy individuals may enter the calibration sample. The diagnosis is therefore mapped to the status labels of the wrapper: `reference_label` becomes `'control'`, and every other diagnosis keeps its own label. The wrapper accepts as healthy only the text label `'None'`, a whole label of `'healthy'`, `'healthy control(s)'`, or `'control(s)'` (any case), or a binary status (0 = healthy, 1 = patient). Every other label counts as affected, and labels that only resemble a control label (e.g. `'healthy subject'`) stop the transfer with an error. Missing status also stops it, as it does in the evaluation and plotting methods (Steps 7 and 8). Note that `pd.read_csv` reads the text `None` as a missing value by default, so data that use `'None'` for healthy individuals must either be read with `keep_default_na=False, na_values=['']`, so that empty cells stay missing, or, preferably, be mapped through `reference_label` as in the code.

```python
external["status"] = external["diagnosis"].where(
    external["diagnosis"].ne(reference_label), "control")
new_sites = sorted(set(external.site) - set(fit_data.site))
proxy_site = reference_site
transfer = {}
for site in new_sites:
    result = site_transfer(
        reference_path, fit_data, external, new_site=site,
        selected_site=proxy_site, sample_size=calibration_size,
        y_val=y_val, x_vals=x_vals, save_folder=str(out_dir / "transfer"),
        affected=external["status"], sampling_strategy="stratified_age",
        iterations=transfer_cycles,
    )
    if not result.converged:
        print(f"{site}: adjustment model not converged in "
              f"{transfer_cycles} cycles; raise the limit, refit "
              "and compare the two fits (see Troubleshooting)")
    transfer[site] = {"path": result.gam_refit_model_path,
                      "calibration": list(result.train_set_index),
                      "converged": result.converged}

calibration_rows = [i for t in transfer.values() for i in t["calibration"]]
external.loc[calibration_rows, ["subject_id", "site_label"]].to_csv(
    out_dir / "calibration_subjects.csv", index=False)
```

`sample_size` is a fraction of the site's healthy individuals if it lies between 0 and 1, and a number of individuals otherwise. As in the paper's external cohort, the example uses a fraction of 0.2 and up to 200 RS cycles, and a site needed at least 100 individuals. In the paper's calibration-size sweep, which refits the location intercept only, about 20 calibration individuals sufficed at every site, whereas five helped at only half of them; the example keeps the default four-parameter refit, because its site effect also enters *σ* (see above). With `sampling_strategy="stratified_age"`, `stratified_age_sampling` cuts the healthy individuals' ages at quantiles into ten bins of equal count (one per individual when fewer than ten are drawn) and draws the same number from each (the youngest bins take one more when the sample does not divide evenly), with a fixed random seed. Each adjustment model is saved as `gam_refit_<site>_<size>.rds`, where `<size>` is the percentage for a fraction (e.g. `20` for 0.2) or `n` followed by the number of calibration individuals (e.g. `n20`). The adjustment model is needed, together with the reference model and the fitting table, whenever individuals of that site are scored. If an adjustment model has not converged, fit it again with the same sampling settings and a higher limit, for example 500 cycles, and save the refit to a separate `save_folder` so that both fits are kept. Some fits approach their optimum only slowly. If convergence is still not reached, compare the coefficients and z-scores of the two fits, and use the model only when they no longer differ materially (see Troubleshooting). The `converged` entry of `transfer` marks the sites that need this check before they are scored in Step 11.

**Step 11. Score and evaluate held-out external individuals**

Evaluate the transfer only on individuals who were not used for calibration. The reference model knows only the fitting sites, so the site of the held-out individuals is set to the proxy site before scoring; the adjustment model then replaces the proxy's offsets with those of the new site. Without the adjustment (`proxy only`), the scores show how far the new site deviates from the proxy, which is the baseline the transfer should improve on.

```python
held_out = external.drop(index=calibration_rows)
external_scores, external_metrics = [], []
for site in new_sites:
    path = transfer[site]["path"]
    sample = held_out.loc[held_out.site.eq(site)].copy()
    sample["site"] = proxy_site
    percentiles = model.get_centile_position(
        sample, fit_data, mode="individual",
        use_transfer=True, gam_refit_path=path)
    external_scores.append(sample[[
        "subject_id", "site_label", "age", "sex", "diagnosis", y_val
    ]].assign(
        z_proxy_only=model.z_score(sample, fit_data),
        z_transfer=z_score_transfer(model, path, sample, fit_data),
        percentile_transfer=np.asarray(percentiles).ravel()))

    controls = sample.loc[sample.status.eq("control")]
    for method, adjustment in [("proxy only", None), ("transfer", path)]:
        external_metrics.append(evaluate_sample(
            model, controls, adjustment_path=adjustment
        ).assign(site_label=controls.site_label.iloc[0], method=method,
                 n=len(controls)))
    model.plot_z_scores(
        sample, fit_data, affected=sample["status"],
        use_transfer=True, gam_refit_path=path,
        save_image=str(out_dir), file_name=f"external_z_scores_{site}")

pd.concat(external_scores).to_csv(out_dir / "external_scores.csv", index=False)
pd.concat(external_metrics).to_csv(out_dir / "external_metrics.csv", index=False)
```

The calibration is judged on the held-out healthy individuals (Table 1): after transfer, their z-scores should have a mean near 0 and an SD near 1 at every new site, and their tails should match the normal reference. Patients are scored against the transferred norms but are not used to judge the calibration. As in Step 7, sites with few held-out healthy individuals give unstable summaries; the calibration sample is taken from the same healthy individuals, so the site needs enough of them for both. The adjustment is itself estimated from a sample: with about 20 calibration individuals, the held-out mean of a single outcome can differ from 0 by a few tenths for one draw, so judge the calibration across sites or outcomes rather than from one value. Do not tune `calibration_size`, the proxy site, or the adjusted parameters on these held-out scores.

## Extending the use case

Each outcome needs its own model, family check, and diagnostics. Rescale every outcome so that its values are of order 1–100, as with the paper's factors (10 for cortical thickness, 0.01 for subcortical volumes, 10<sup>−5</sup> for intracranial volume), not in the thousands or millions. For many regions, `model_utils.run_multiple_formula_models` fits and compares the same candidate formulas across outcomes in parallel.

Other families are used by changing `family` in the settings block (e.g. `BCT`, `NO`), which sets the family in the R formula; the scoring and plotting methods always use the fitted model's own family.

Additional covariates are added to `x_vals` and to the R formula. Whether a covariate improves the model beyond chance can be tested with `model_utils.run_models_with_permutation`: it compares the AIC and BIC gain from adding the covariate with the gains obtained after randomly permuting the outcome.

For transfer, `params_to_adjust` restricts the adjustment to some parameters (e.g. `['mu']` for small calibration samples when, as in the paper's model, site enters only the location), and `pin_unadjusted_params=True` holds the other parameters at the reference model's values while the adjustment model is fitted. When the new site mixes acquisition settings, `adjustment_covariates` (e.g. `['field_strength']`) adds them to the adjustment model, and `covariate_params` chooses the parameters that receive them (all adjusted parameters by default). Every level of such a covariate must be present in the calibration sample, and the same columns must be passed again whenever this site is scored. `multisite_transfer` runs Step 10 for several sites at once; it saves the adjustment models in `<save_folder>/adjustment_models/` and returns, for each site, the same information as `site_transfer` (model path, calibration individuals, convergence). The file names give only the site and the calibration size, so runs with other settings (e.g. another proxy site or other adjusted parameters) need their own `save_folder`.

For further plots, `plot_continuous_centiles` splits the curves by discrete or continuous covariates and shades the estimation uncertainty beyond the outermost centiles.

## Expected outputs

All files are written to `out_dir` (Table 2); model-scale values are in units of 10<sup>5</sup> mm<sup>3</sup> unless marked `_mm3`.

**Table 2. Files written by the protocol.**

| File | Content |
|---|---|
| `software_versions.csv` | Python, R, rpy2, R gamlss and gamlss.dist, and wrapper versions (Step 1). |
| `site_codes.csv` | Original site labels and the codes used in the models (Step 1). |
| `fit_data.csv`<br>`known_test_data.csv` | The fitting and known-site evaluation splits (Step 2). |
| `etiv_site_scale.rds`<br>`etiv_age_scale.rds`<br>`candidate_models.csv` | The candidate models and their AIC, BIC, and convergence (Step 4). |
| `known_site_scores.csv` | Predicted parameters, percentile, and z-score per held-out individual (Step 6). |
| `known_site_metrics.csv`<br>`known_site_metrics_by_site.csv` | Pooled and per-site evaluation (Step 7). |
| `reference_centiles.csv`<br>`reference_centiles.png`<br>`site_adjusted_plot_data.csv`<br>`known_site_z_scores_*.png` | Centile curves in mm<sup>3</sup> and the plots (Step 8). |
| `reference_model.rds` | The selected reference model (Step 9). |
| `transfer/gam_refit_<site>_<size>.rds`<br>`calibration_subjects.csv` | One adjustment model per new site (`<size>`: the percentage for a fraction, e.g. `20` for 0.2, or `n` followed by the number of calibration individuals, e.g. `n20`) and the individuals used to fit it (Step 10). |
| `external_scores.csv`<br>`external_metrics.csv`<br>`external_z_scores_<site>_*.png` | Held-out external z-scores with and without transfer, the evaluation of the healthy individuals, and the plots (Step 11). |

## Troubleshooting

Common problems and their solutions are listed in Table 3.

**Table 3. Troubleshooting.**

| Problem | Cause and solution |
|---|---|
| Site random effects are near zero, and `site_correction` hardly moves the points. | The outcome values are too large for `re()` (thousands or millions). Rescale the outcome so that its values are of order 1–100 (Step 1). |
| A candidate model does not converge. | Increase the number of cycles (e.g. `RS(100)`), use `method=mixed(10, 50)`, or simplify the *σ* formula. Prefer a converged candidate. If none converges even with a higher limit, the example code stops; select a candidate by hand, and only once its fit has stopped changing as the limit rises. |
| `Error in shapiro.test(z_scores) : sample size must be between 3 and 5000` | Fewer than three individuals in an evaluated group. Skip or pool small sites (Step 7). |
| NaN z-scores, percentiles or centiles with the warning `row(s) have no prediction (e.g. unseen site, missing input)`, or `evaluate: no healthy subject has a z-score`, when scoring external individuals | The site of the individuals is not a fitting site. Set it to the proxy site and use the adjustment model (Step 11). |
| `Unclear affected-status label(s)` | A status label resembles a control label but is not one. Rename it as the message describes (Step 10). |
| `missing (NaN) affected status` in the transfer | Assign every external individual a status; use `treat_missing_as_healthy=True` only if missing status truly means healthy. |
| `subjects have a missing affected status (NaN or None)` in an evaluation or a plot | Give every individual a status or drop the unlabelled rows; use `treat_missing_as_healthy=True` only if missing status truly means healthy (Steps 7 and 8). |
| The adjustment model does not converge (`adjustment model did not converge in … RS cycles`). | The optimum may be reached only gradually, or there may be too few calibration individuals for the parameters adjusted. Refit first with a higher cycle limit (e.g. `iterations=500`, in a separate `save_folder`). If it still fails to converge, check whether the refit changes the coefficients or the resulting z-scores materially; if it does, increase the calibration sample if the site has enough healthy individuals, or adjust fewer parameters (e.g. `params_to_adjust=['mu']`; see Step 10 for when this is appropriate). |
| The transfer stops with `sample_size (…) exceeds available data (…)` or `… resolves to 0 samples`. | The requested calibration sample does not fit the site's healthy individuals. Request no more individuals than the site has or, for a small fraction, use a larger fraction or an absolute count. |
| R prints `There is a discrepancy between the original and the re-fit used to achieve 'safe' predictions` when predicting for new data. | An expected notice from the R function `predict.gamlss` about its refit for new data; it is not an error of the wrapper. |
| R crashes or `rpy2` raises import or segmentation errors. | Python, R, and `rpy2` come from different installations. Use the environment supplied with the wrapper ([NormGAMLSS repository](https://github.com/NormGAMLSS/NormGAMLSS)). |

