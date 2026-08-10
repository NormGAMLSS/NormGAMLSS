# Smoothing Terms

Smoothing allows modeling non-linear relationships.

## P-splines with pvc()

Most common smoothing function:

```python
y ~ pvc(age)                      # Basic smooth
y ~ pvc(age, df=5)                # Specify degrees of freedom
y ~ pvc(age, by = as.factor(sex)) # Separate smooths by group
```

`pvc(x)` (no `by=`) is a P-spline smooth, same as the older `pb(x)` function.
This package uses `pvc()` everywhere -- including when there's no `by=` --
so there's only one smoothing function to remember, and formulas that do
need a `by=` group split don't require switching functions.

## The `by=` Parameter

Creates separate smooth functions for each group:

```python
# Different age curves for each sex
pvc(age, by = as.factor(sex))
```

**With main effect (recommended):**
```python
y ~ pvc(age, by = as.factor(sex)) + as.factor(sex)
```
- Different slopes AND intercepts
- More flexible

**Without main effect:**
```python
y ~ pvc(age, by = as.factor(sex))
```
- Different slopes but constrained intercepts

## Degrees of Freedom

Controls smoothness:
- Higher df = more flexible (may overfit)
- Lower df = smoother (may underfit)
- Let GAMLSS choose automatically when possible

## Example from Documentation

```python
# Age effect varies by sex
pvc(age, by = as.factor(sex))
```

This creates completely separate smoothing curves for each sex level, allowing age to affect the outcome differently for each group.

**Note:** GAMLSS has a couple of known quirks around factor-varying smooths --
the older `pb()` function silently ignores a `by=` argument instead of
splitting by group, and `pvc(..., by=..., df=<fixed>)` used to fail when
predicting on new data. Both are handled automatically by this package now,
so `pvc(x, by=<factor>)` just works as shown above.

For more smoothing options, see the [GAMLSS additive terms manual](https://www.gamlss.com/).
