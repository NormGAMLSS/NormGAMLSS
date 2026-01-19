## Description
This package provides Python bindings and utilities for fitting and analyzing
**Generalized Additive Models for Location, Scale and Shape (GAMLSS)** by
integrating the **R `gamlss` package** via the `rpy2` interface.

It allows users to define, fit, evaluate, and reuse GAMLSS models from Python,
while leveraging the mature and feature-rich GAMLSS implementation in R.

The response distribution’s **location, scale, skewness, and kurtosis** can be
modeled as functions of explanatory variables using flexible distributions and
link functions.

---

## Installation
**Important**</br>
Python, R, `rpy2`, and the R package `gamlss` **must all come from the same environment**. Mixing system R with conda/micromamba Python will cause crashes (especially in Jupyter).

### 1. Create a micromamba / conda environment
```bash
  conda env create -f environment.yml
  conda activate gamlss
```
### 2. Register Project in pip
```bash
  python -m pip install -e . --no-deps
```

### 3. Install R package gamlss
```bash
  R -q -e "install.packages('gamlss', repos='https://cloud.r-project.org')"
```

### 4. (Optional) Jupyter support
If you want to use the package in Jupyter:
```bash
  python -m ipykernel install --user --name gamlss --display-name "Python (gamlss)"
```

### 5. Verify Installation
Verify that the installation ran successful by executing the following commands in your terminal:
```bash
  python -c "import gamlss_python; print(gamlss_python.__file__)"
  python -c "import rpy2.robjects as ro; print(ro.r('R.version.string'))"
  python -c "from gamlss_python import Gamlss; print('Gamlss import OK')"
```
### Important!
Do not install `rpy2` via pip.

Install `r-base` and `rpy2` via conda-forge (micromamba/conda).

This project is installed with `pip -e . --no-deps` via `environment.yml` to avoid pip/conda conflicts.


## Usage
Here's a basic example of how to use the GAMLSS package:

```python
from gamlss_python import Gamlss

model = Gamlss(
  model_name="my_model",
  x_vals=["age", "sex", "site"],
  y_val="outcome"
)

model.fit(
  r_code="""
  model <- gamlss(
    y ~ pb(age, by = as.factor(sex)) + re(random=~1|as.factor(site)),
    sigma.formula = ~ pb(age) + re(random=~1|as.factor(site)),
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

For more detailed usage and examples, please refer to the [Notion GAMLSS Documentation](https://www.notion.so/Documentation-of-GAMLSS-python-package-e0f3230be6f745c1940da228af859977/) and examples in the file quick_module_use.ipynb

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

