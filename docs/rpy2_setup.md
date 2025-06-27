# R Integration with rpy2

This package leverages R's powerful GAMLSS implementation through rpy2. Here's how the integration works:

## Basic Setup

```python
import rpy2.robjects as robjects
from rpy2.robjects.packages import importr
from rpy2.robjects import pandas2ri

# Activate pandas conversion
pandas2ri.activate()

# Import R packages
gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
```

## Running R Code

You can execute R code directly:

```python
# Direct R execution
result = robjects.r('1 + 2')

# Using imported packages
bic_value = stats.BIC(robjects.r['model_name'])[0]
```

## Data Transfer

Convert between Python pandas and R data.frames automatically:

```python
# Python DataFrame automatically converts to R
model.fit(r_code="...", data=python_dataframe)
```
