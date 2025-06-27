# Link Functions

Link functions connect the linear predictor to the parameter scale.

## Common Link Functions

From your model output, you'll see:

### Identity Link
```
Mu link function: identity
```
- No transformation: parameter = linear predictor
- Used for location parameters that can be any real number

### Log Link  
```
Sigma link function: log
```
- Ensures positive values: log(parameter) = linear predictor
- To get actual value: parameter = exp(estimate)
- Used for scale parameters (sigma, tau)

## Important Note

**Always apply inverse link to get actual parameter values:**

```python
# For log link
actual_sigma = exp(coefficient_estimate)

# For identity link  
actual_mu = coefficient_estimate
```

This is automatically handled in the `predict_all` function, but important to know for interpretation.
