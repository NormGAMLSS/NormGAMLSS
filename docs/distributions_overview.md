# Distribution Families in GAMLSS

GAMLSS supports over 100 distribution families through the `gamlss.dist` package.

## Common Distributions

- **SHASH** (Sinh-Arcsinh): Flexible for skewness and kurtosis
- **GA** (Gamma): For positive continuous data
- **NO** (Normal): Traditional normal distribution
- **BE** (Beta): For data between 0 and 1

## Selecting Distributions

Use `fitDist()` to find the best distribution for your data:

```python
gamlss_dist = importr('gamlss.dist')
# R code for distribution fitting
robjects.r('''
best_dist <- fitDist(y, type="realline")
''')
```

## Family Specification

```python
# In model fitting
family = SHASH()    # Four parameters (mu, sigma, nu, tau)
family = GA()       # Two parameters (mu, sigma)
family = NO()       # Two parameters (mu, sigma)
```

For complete list of distributions, see the [GAMLSS manual](https://www.gamlss.com/).
