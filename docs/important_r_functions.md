# Important R Functions

A quick reference for the R functions most commonly used through this package.

## From `gamlss` Package

```python
gamlss = importr('gamlss')
```

- `gamlss()`: Main fitting function
- `stepGAIC()`: Model selection
- `centiles()`: Compute centiles/percentiles
- `plot()`: Diagnostic plots
- `predictAll()`: Predictions for new data

## From `base` Package

```python
base = importr('base')
```

- `summary()`: Model summary statistics
- `plot()`: Create diagnostic plots

## From `stats` Package

```python
stats = importr('stats')
```

- `AIC()`: Akaike Information Criterion
- `BIC()`: Bayesian Information Criterion  
- `coef()`: Extract coefficients
- `fitted()`: Get fitted values
- `residuals()`: Extract residuals

## From `gamlss.dist` Package

```python
gamlss_dist = importr('gamlss.dist')
```

- `fitDist()`: Find best distribution
- `histDist()`: Distribution histogram

## Usage Examples

```python
# Model summary
model_summary = base.summary(robjects.r['model_name'])

# Get BIC value
bic = stats.BIC(robjects.r['model_name'])[0]

# List all functions in a package
functions = robjects.r('ls(pos = "package:stats")')
```

For complete function documentation, use:
```python
robjects.r('help(AIC)')
```