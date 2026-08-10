# R Integration with rpy2

This package leverages R's powerful GAMLSS implementation through rpy2. Here's how the integration works:

## Basic Setup

```python
import rpy2.robjects as robjects
from rpy2.robjects.packages import importr
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

# Import R packages
gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
```

Converting a pandas DataFrame to an R data.frame is scoped to a `with localconverter(...)`
block rather than activated globally (the global `pandas2ri.activate()` API was removed in
rpy2 3.6+ -- see the Installation Guide). This is the pattern used throughout the package,
for example inside `Gamlss.fit()`:

```python
with localconverter(robjects.default_converter + pandas2ri.converter):
    r_dataframe = robjects.conversion.py2rpy(python_dataframe)
    robjects.globalenv['my_data'] = r_dataframe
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
