# Convergence Problems

## Common Symptoms

- Model doesn't converge after maximum iterations
- Warning messages about convergence
- Unrealistic parameter estimates
- Very large or very small coefficients

## Solutions

### Increase Iterations
```python
# Default
method = RS(50)

# Increased iterations
method = RS(100)
method = RS(200)
```

### Try Different Optimization Methods
```python
# Rigby-Stasinopoulos algorithm (default)
method = RS(100)

# Conjugate Gradient
method = CG()

# Other options available in GAMLSS
```

### Simplify the Model
```python
# Remove complex interactions
# Before: pb(age, by = as.factor(sex)) + as.factor(sex)
# Try: pb(age) + as.factor(sex)

# Reduce smoothing complexity
# Before: pb(age)
# Try: pb(age, df=3)

# Use simpler distribution
# Before: family = SHASH()
# Try: family = GA()
```

### Check Data Quality
```python
# Look for extreme outliers
print(df.describe())

# Check for missing values
print(df.isnull().sum())

# Ensure proper data types
print(df.dtypes)
```

### Random Effects Issues

From your troubleshooting documentation:
```python
# If random effects cause convergence issues
# Use working syntax
re(random=~1|as.factor(site))

# Or try without random effects first
as.factor(site)
```

## When Nothing Works

1. **Start with simplest model** and add complexity gradually
2. **Check original GAMLSS documentation** for distribution-specific issues
3. **Consider data transformation** if distribution assumptions violated
4. **Try different distribution families**

## Monitoring Convergence

```python
# Check convergence status
converged = robjects.r['model_name'].rx2('converged')[0]
print(f"Model converged: {converged}")
```
