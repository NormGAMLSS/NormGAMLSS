# Understanding R Integration and External Packages

This chapter covers the R integration aspects and available packages that complement the practical notebooks.

## External R Packages Available

Beyond the core `gamlss`, `base`, and `stats` packages, several additional R packages extend GAMLSS functionality:

**Core GAMLSS Packages:**
- `gamlss.dist`: 100+ distribution families (gamma, Weibull, beta, etc.)
- `gamlss.add`: Additional additive terms (penalized splines, neural networks)
- `gamlss.mx`: Mixed effects GAMLSS models
- `gamlss.tr`: Truncated versions of distributions
- `gamlss.cens`: Tools for censored response variables
- `gamlss.data`: Example datasets

**Import packages in Python:**
```python
gamlss_dist = importr('gamlss.dist')
gamlss_add = importr('gamlss.add')
# Install if needed:
# robjects.r('install.packages(c("gamlss.dist", "gamlss.add"))')
```

**Explore package functions:**
```python
functions_list = robjects.r('ls(pos = "package:stats")')
print(functions_list)

# Get help for specific functions:
stats = importr('stats')
function_help = robjects.r('help(AIC)')
```

## Two Ways of Using R Functions

**Method 1: Through imported packages (Recommended)**
```python
# Import the package first
stats = importr('stats')
base = importr('base')

# Use the function
bic = stats.BIC(robjects.r['model_name'])[0]
model_summary = base.summary(robjects.r['model_name'])
```

**Method 2: Direct R calls**
```python
# Direct call (sometimes has display issues)
robjects.r['BIC']("model_shash")

# For Python output, wrap with pandas2ri
import rpy2.robjects.pandas2ri as pandas2ri
pandas2ri.activate()
result = pandas2ri.rpy2py(robjects.r['BIC'](robjects.r['model_shash']))
```

## Plotting R Graphics in Python

```python
from rpy2.robjects.packages import importr
from IPython.display import Image

grdevices = importr('grDevices')

# Initialize graphics device
grdevices.png(file="plot.png", width=600, height=400)

# Your plotting code here
base.plot(robjects.r['model_name'])

# Close device and display
grdevices.dev_off()
Image(filename='plot.png')
```

## Getting Model Parameters

**View all available parameters:**
```python
keys = robjects.r.names(robjects.r['model_name'])
print(keys)
```

**Access specific parameters:**
```python
aic_value = robjects.r['model_name'].rx2('aic')[0]
coefficients = robjects.r['model_name'].rx2('mu.coefficients')
global_deviance = robjects.r['model_name'].rx2('G.deviance')[0]
```
