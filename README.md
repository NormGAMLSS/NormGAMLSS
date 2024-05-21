## Description

The GAMLSS package provides a framework for fitting and analyzing generalized additive models for location, scale, and shape. It allows for modeling the response variable's mean, variance, skewness, and kurtosis as functions of explanatory variables using various distributions and link functions.

This Python package integrates with the R programming language using the `rpy2` library to leverage the functionality of the GAMLSS package in R.

## Features

- Fit GAMLSS models using various distributions and link functions
- Predict from fitted GAMLSS models
- Calculate Z-scores for test data
- Plot Z-scores against age with centile lines and outlier identification
- Perform permutation testing to compare models
- Compare multiple models based on AIC and BIC values
- Diagnostic plots for model assessment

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
from gamlss import Gamlss

# Create an instance of the Gamlss class
model = Gamlss(model_name='my_model', x_vals=['x1', 'x2'], y_val='y')

# Fit the model
model.fit(r_code="""
    {model_name} <- gamlss({y_val} ~ pb({x_vals[0]}) + {x_vals[1]}, 
        data = r_data, family = SHASH())
    """, data=train_data)

# Make predictions
predictions = model.predict_all(test_data)

# Calculate Z-scores
z_scores = model.z_score(test_data)

# Plot Z-scores
model.plot_z_scores(test_data, affected=affected_status)
```

For more detailed usage and examples, please refer to the [Notion GAMLSS Documentation](https://www.notion.so/Documentation-of-GAMLSS-python-package-e0f3230be6f745c1940da228af859977/) and examples in the file developing_gamlssV1.ipynb


## Acknowledgments

- The GAMLSS package in R: [https://www.gamlss.com/](https://www.gamlss.com/)
- The `rpy2` library: [https://rpy2.github.io/](https://rpy2.github.io/)
"""
