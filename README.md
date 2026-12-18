## NormGAMLSS: Normative Modeling in GAMLSS

This package provides Python bindings and high-level utilities for fitting, evaluating, and deploying **Generalized Additive Models for Location, Scale and Shape (GAMLSS)** with a **dedicated focus on normative modeling**.

The software is an outcome of methodological and applied work at the [Laboratory for Mental Health Mapping (MHM-Lab)](https://mhm-lab.github.io).

Unlike generic GAMLSS wrappers, this package is **purpose-built for normative modeling workflows**, offering reproducible routines for:

- **Defining normative models** with covariate-dependent location, scale, skewness, and kurtosis  
- **Evaluating models** using predictive, calibration, and deviation-based metrics  
- **Transferring trained models to unseen sites or cohorts** without refitting  

Importantly, **model transfer for GAMLSS-based normative models**—a key requirement in multi-site neuroimaging and clinical studies—**extends the offset-based recalibration outlined by Dinga et al. (2021)**, which was demonstrated in R for a single distribution family with only the location and scale adjusted. This package brings transfer to Python and generalises it to any GAMLSS family and link function, to all four distributional parameters (or any subset of them) and to site-level covariates such as field strength, enabling reuse of large reference models while preserving their normative structure.

The framework captures age-dependent, nonlinear, and heteroscedastic population trajectories via smooth, covariate-dependent distributional parameters, while integrating seamlessly with modern Python-based machine-learning, neuroimaging, and data-science pipelines.

### Citation

If this package is useful in your work, please consider citing:

1. Sharma et al., (2026). [Transferable conditional brain charts link cortico-subcortical structure to Alzheimer's disease progression](https://arxiv.org/abs/2610.21660). arXiv:2610.21660  
2. Yanwu et al., (2026). [A normative reference for large-scale human brain dynamics across the lifespan](https://www.biorxiv.org/content/10.64898/2026.03.06.710057v1.abstract). bioRxiv  
3. Yanwu et al., (2026). [Lamellar Normative Modelling of the Hippocampus Across the Human Lifespan](https://www.biorxiv.org/content/10.64898/2026.05.02.722431v2.abstract). bioRxiv  
4. Sicheng et al., *in preparation*  
5. Mallus et al., (2026). [A Lifespan Normative Reference for Spectral Signatures of Brain Activity](https://doi.org/10.21203/rs.3.rs-9544150/v1). Research Square  

For general background on normative modeling, we recommend:

- [Marquand et al. (2019). *Conceptualizing mental disorders as deviations from normative functioning*. Molecular Psychiatry](https://www.nature.com/articles/s41380-019-0441-1)  
- [Rutherford et al. (2022). *The normative modeling framework for computational psychiatry*. Nature Protocols](https://www.nature.com/articles/s41596-022-00696-5)

---

## Installation

### Quick install with pip
```bash
pip install normgamlss
```

pip installs only the Python side. R (4.1.2 or newer) and the R package `gamlss` must be installed separately, and they must be the R that `rpy2` uses. If you are setting up from scratch, the conda method below gives you a matching R, Python and `rpy2` in one step.

### Recommended: Conda Environment Method

This method ensures R, Python, and rpy2 are all from the same environment, preventing compatibility issues.

**Important:** Python, R, `rpy2`, and the R package `gamlss` **must all come from the same environment**. Mixing system R with conda/micromamba Python will cause crashes (especially in Jupyter).

#### 1. Create a conda environment
```bash
conda env create -f environment.yml
conda activate gamlss
```

#### 2. Install the package
```bash
python -m pip install -e . --no-deps
```

**Note:** The `--no-deps` flag prevents pip from reinstalling dependencies that conda already provided.

#### 3. Install R gamlss package
```bash
R -q -e "install.packages('gamlss', repos='https://cloud.r-project.org')"
```

#### 4. (Optional) Jupyter support
If you want to use the package in Jupyter:
```bash
python -m ipykernel install --user --name gamlss --display-name "Python (gamlss)"
```

#### 5. Verify Installation
```bash
python -c "import normgamlss; print(normgamlss.__file__)"
python -c "import rpy2.robjects as ro; print(ro.r('R.version.string'))"
python -c "from normgamlss import Gamlss; print('Gamlss import OK')"
```

---

### Alternative: Existing Environment Method

If you already have a working Python environment with a compatible `rpy2` installation, you can use this simpler approach:

#### 1. Clone the repository
```bash
git clone https://github.com/NormGAMLSS/NormGAMLSS
cd NormGAMLSS
```

#### 2. Install the package
```bash
pip install -e . --no-deps
```

`--no-deps` keeps pip from changing the package versions already in your environment.

**Prerequisites:**
- Python 3.10 (the tested version) with `rpy2` 3.5.x already installed
- R 4.1.2+ installed on your system
- R `gamlss` package installed

#### 3. Install R gamlss package (if not already installed)
```r
# In R console:
install.packages("gamlss")
```

#### 4. Restart your Python kernel
If using Jupyter notebooks, restart the kernel to recognize the new package.

**Note:** If you encounter rpy2 compatibility issues, use the recommended conda environment method instead.


### Upgrading from gamlss_python (0.1.x)

The package was renamed from `gamlss_python` to `normgamlss` in version 0.2.0. Old code keeps working: `import gamlss_python` (and its modules) still works but shows a `FutureWarning`. Please change your imports to `normgamlss`; the old name will be removed in a future release.

To upgrade an existing installation, run from the repository folder:
```bash
python -m pip uninstall gamlss_python
python -m pip install -e . --no-deps
```

## Usage
Here's a basic example of how to use the GAMLSS package:

```python
from normgamlss import Gamlss

model = Gamlss(
  model_name="my_model",
  x_vals=["age", "sex", "site"],
  y_val="outcome"
)

model.fit(
  r_code="""
  model <- gamlss(
    y ~ pvc(age, by = as.factor(sex)) + re(random=~1|as.factor(site)),
    sigma.formula = ~ pvc(age) + re(random=~1|as.factor(site)),
    nu.formula = ~ 1,
    tau.formula = ~ 1,
    family = SHASH(),
    method = RS(50)
  )
  """,
  data=df_train
)

# Diagnostics
model.plot_diagnostics()

# Z-scores
z_scores = model.z_score(test_data, train_data)
model.plot_z_scores(test_data, train_data, affected=test_data["condition"])

# Save / load model
model.save_model("model.rds")
loaded_model = Gamlss.load_model("model.rds")
```

For more detailed usage and examples, please refer to the [documentation](https://normgamlss.github.io/NormGAMLSS/).

## Features
- Fit GAMLSS models using various distributions and link functions
- Predict from fitted GAMLSS models
- Calculate and plot Z-scores for test data
- Generate and visualize centile plots
- Perform model comparisons based on AIC and BIC
- Conduct permutation testing for robust model evaluation
- Create diagnostic plots for model assessment
- Parallel processing support for efficient computation
- Caching mechanism for storing and reusing model results
- Save and load fitted models for later use
- Site transfer functionality for testing new sites without retraining

## Advanced Features (Updated Version)
- Parallel Processing: Utilize multiple CPU cores for faster computation of multiple models.
- Caching: Store and reuse model results to save time on repeated analyses.
- Brain Visualization: Map statistical results onto brain surface models for intuitive interpretation.
- Model Saving and Loading: Save fitted models and load them later for predictions or further analysis.
- Flexible Multiprocessing: Option to disable multiprocessing if issues arise.
- Enhanced Formula Comparison: Compare different formulas with multiprocessing and model saving capabilities.

## Acknowledgments

- The GAMLSS package in R: [https://www.gamlss.com/](https://www.gamlss.com/)
- The `rpy2` library: [https://rpy2.github.io/](https://rpy2.github.io/)

