# Quick Start Guide

Here's a minimal example to get you started with GAMLSS:

```python
from gamlass_main import Gamlss

# Create an instance of the Gamlss class
model = Gamlss(model_name='my_model', x_vals=['age', 'sex'], y_val='outcome')

# Fit the model
model.fit(
    r_code="""
    model <- gamlss(y ~ pb(age) + as.factor(sex),
        family = SHASH(),
        method = RS(50)
    )
    """,
    data=df_train
)

# Get model summary
model_summary = base.summary(robjects.r['my_model'])
print(model_summary)
```

This example demonstrates the basic workflow of fitting a GAMLSS model with smoothing terms for age and a factor for sex.
