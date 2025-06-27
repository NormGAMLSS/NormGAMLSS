# Formula Syntax Guide

## Basic Syntax

```python
y ~ predictors                    # For mu parameter
sigma.formula = ~ predictors      # For sigma parameter
nu.formula = ~ predictors         # For nu parameter  
tau.formula = ~ predictors        # For tau parameter
```

## Predictor Types

### Linear Terms
```python
y ~ age + sex                     # Linear effects
```

### Factor Variables
```python
y ~ as.factor(site)              # Categorical variable
y ~ as.factor(sex)               # Binary factor
```

### Smoothing Terms
```python
y ~ pb(age)                      # P-spline smooth
y ~ pb(age, df=5)                # Specify degrees of freedom
```

### Interactions
```python
y ~ pb(age, by = as.factor(sex)) # Separate curves by sex
y ~ age * sex                    # Linear interaction
```

### Random Effects (Working Syntax)
```python
# Method 1
y ~ random(as.factor(site))

# Method 2 (Preferred)  
y ~ re(random=~1|as.factor(site))
```

## Complete Example

From your documentation:

```python
model <- gamlss(
    y ~ pb(age, by = as.factor(sex)) + re(random=~1|as.factor(site)),
    sigma.formula = ~ pb(age) + re(random=~1|as.factor(site)),
    nu.formula = ~ 1,
    tau.formula = ~ 1,
    family = SHASH(),
    method = RS(50)
)
```

## Important Notes

- Use `as.factor()` for categorical numeric variables
- Include main effects when using interactions
- Start with simpler formulas and add complexity
