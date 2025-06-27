# Smoothing Terms

Smoothing allows modeling non-linear relationships.

## P-splines with pb()

Most common smoothing function:

```python
y ~ pb(age)                      # Basic smooth
y ~ pb(age, df=5)                # Specify degrees of freedom
y ~ pb(age, by = as.factor(sex)) # Separate smooths by group
```

## The `by=` Parameter

Creates separate smooth functions for each group:

```python
# Different age curves for each sex
pb(age, by = as.factor(sex))
```

**With main effect (recommended):**
```python
y ~ pb(age, by = as.factor(sex)) + as.factor(sex)
```
- Different slopes AND intercepts
- More flexible

**Without main effect:**
```python
y ~ pb(age, by = as.factor(sex))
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
pb(age, by = as.factor(sex))
```

This creates completely separate smoothing curves for each sex level, allowing age to affect the outcome differently for each group.

For more smoothing options, see the [GAMLSS additive terms manual](https://www.gamlss.com/).
