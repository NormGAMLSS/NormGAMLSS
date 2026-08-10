# Common Issues and Solutions

## Convergence Problems

### Symptoms
- Model doesn't converge
- Warning messages about iterations
- Unrealistic parameter estimates

### Solutions
```python
# Increase iterations
method = RS(100)  # Instead of RS(50)

# Try different optimization
method = CG()     # Conjugate gradient

# Simplify model
# Remove complex interactions or smoothing terms
```

## Random Effects Not Working

### Problem
Random effects appear in model call but don't actually work.

### Solution
Use proper syntax:
```python
# Don't use this
random = ~ 1|site

# Use this instead  
re(random=~1|as.factor(site))
```

## Memory Issues

### For Large Datasets
```python
# Reduce smoothing complexity
pvc(age, df=5)  # Fewer degrees of freedom

# Use simpler distributions
family = GA()  # Instead of SHASH()
```

## Plotting Errors

### R Graphics in Python
```python
# Always wrap plots
grdevices.png(file="plot.png", width=600, height=400)
# ... plotting code ...
grdevices.dev_off()

# Then display
from IPython.display import Image
Image(filename='plot.png')
```

## Data Transfer Issues

### Pandas to R
```python
# Scope the conversion to a with-block rather than activating it globally
# (pandas2ri.activate() was removed in rpy2 3.6+)
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

with localconverter(robjects.default_converter + pandas2ri.converter):
    r_dataframe = robjects.conversion.py2rpy(df)

# Check data types
print(df.dtypes)  # Should be compatible types
```

## Model Comparison Errors

### AIC/BIC Calculation
```python
# Use proper model access
aic_value = robjects.r['model_name'].rx2('aic')[0]

# Not just
aic_value = stats.AIC(robjects.r['model_name'])
```
