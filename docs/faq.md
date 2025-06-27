# Frequently Asked Questions

## Model Fitting

**Q: Why isn't my random effects syntax working?**

A: Use the proper syntax from our testing:
```python
# This doesn't work
random = ~ 1|site

# Use this instead
re(random=~1|as.factor(site))
```

**Q: Should I include main effects with interactions?**

A: Yes, generally recommended:
```python
# Recommended
y ~ pb(age, by = as.factor(sex)) + as.factor(sex)

# Less flexible  
y ~ pb(age, by = as.factor(sex))
```

## Interpretation

**Q: How do I get actual parameter values from coefficients?**

A: Apply the inverse link function:
```python
# For log link (sigma, nu, tau)
actual_value = exp(coefficient)

# For identity link (mu)
actual_value = coefficient
```

**Q: What do the diagnostic statistics mean?**

A: Target values from your documentation:
- Mean ≈ 0, Variance ≈ 1, Skewness ≈ 0, Kurtosis ≈ 3

## Technical Issues

**Q: Why am I getting plotting errors?**

A: Always wrap R plots:
```python
grdevices.png(file="plot.png", width=600, height=400)
base.plot(robjects.r['model_name'])
grdevices.dev_off()
```

**Q: How do I handle new sites?**

A: Use the site transfer functionality:
```python
# Built into your package
model.site_transfer(new_site_data)
```

## Model Selection

**Q: Which distribution should I use?**

A: Start with SHASH for flexibility, use `fitDist()` for data-driven selection.

**Q: How many iterations do I need?**

A: Start with RS(50), increase to RS(100) if convergence issues.

## Getting Help

- Check the [GAMLSS website](https://www.gamlss.com/) for R documentation
- Use `robjects.r('help(function_name)')` for R function help
- Review diagnostic plots carefully
- Start simple and add complexity gradually
