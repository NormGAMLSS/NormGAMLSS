## Description

The GAMLSS package provides a framework for fitting and analyzing generalized additive models for location, scale, and shape. It allows for modeling the response variable's mean, variance, skewness, and kurtosis as functions of explanatory variables using various distributions and link functions.

This Python package integrates with the R programming language using the `rpy2` library to leverage the functionality of the GAMLSS package in R.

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
- 
## Installation

To use this package, you need to have R and the necessary R packages installed. Additionally, you need to install the `rpy2` library in Python.

1. Install R and the required R packages:
   - `gamlss`
   - `base`
   - `stats`
   - `utils`
   - `grDevices`

2. Install the `rpy2` library in Python:
   ```
   pip install rpy2
   ```


## Usage
Here's a basic example of how to use the GAMLSS package:

```python
from gamlass_main import Gamlss

# Create an instance of the Gamlss class
model = Gamlss(model_name='my_model', x_vals=['predictor1', 'predictor2'], y_val='outcome')

# Fit the model
model.fit(r_code="""
    {model_name} <- gamlss({y_val} ~ pb({x_vals[0]}) + {x_vals[1]}, 
        data = r_data, family = SHASH())
    """, data=train_data)

# Get model summary
model_summary = model.get_summary()
print(model_summary)

# Generate diagnostic plots
model.plot_diagnostics()

# Calculate Z-scores
z_scores = model.z_score(test_data)

# Plot Z-scores
model.plot_z_scores(test_data, affected=test_data['condition'])
```

For more detailed usage and examples, please refer to the [Notion GAMLSS Documentation](https://www.notion.so/Documentation-of-GAMLSS-python-package-e0f3230be6f745c1940da228af859977/) and examples in the file quick_module_use.ipynb

## Advanced Features (Updated Version)
- Parallel Processing: Utilize multiple CPU cores for faster computation of multiple models.
- Caching: Store and reuse model results to save time on repeated analyses.
- Permutation Testing: Assess the statistical significance of model improvements.
- Brain Visualization: Map statistical results onto brain surface models for intuitive interpretation.

## Acknowledgments

- The GAMLSS package in R: [https://www.gamlss.com/](https://www.gamlss.com/)
- The `rpy2` library: [https://rpy2.github.io/](https://rpy2.github.io/)

