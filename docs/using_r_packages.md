# Working with R Packages

## Essential Packages

The most important R packages for GAMLSS work:

### gamlss
Main package for model fitting:
- `gamlss()`: Main fitting function
- `stepGAIC()`: Model selection
- `centiles()`: Centile calculation

### base
Core R functions:
- `summary()`: Model summaries
- `plot()`: Diagnostic plots

### stats  
Statistical functions:
- `AIC()`, `BIC()`: Model comparison
- `coef()`: Extract coefficients
- `fitted()`: Get fitted values

### gamlss.dist
Distribution families:
- 100+ distributions available
- `fitDist()`: Distribution fitting

## Loading Packages

```python
# Import packages
gamlss = importr('gamlss')
base = importr('base') 
stats = importr('stats')
gamlss_dist = importr('gamlss.dist')

# List functions in a package
functions = robjects.r('ls(pos = "package:stats")')
print(functions)
```
