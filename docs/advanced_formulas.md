# Advanced Formula Specification

## Interaction Terms with by=

The `by=` parameter creates varying coefficient models:

```python
# Separate age curves for each sex
pvc(age, by = as.factor(sex))
```

This creates completely different smoothing curves for each level of the factor.

### With vs Without Main Effects

**Option 1: With main effect (Recommended)**
```python
y ~ pvc(age, by = as.factor(sex)) + as.factor(sex)
```
- Different slopes AND intercepts by sex
- More flexible modeling

**Option 2: Without main effect**  
```python
y ~ pvc(age, by = as.factor(sex))
```
- Different slopes but constrained intercepts
- Forces curves to meet at age=0

**Note:** GAMLSS has a couple of known quirks around factor-varying smooths --
the older `pb()` function silently ignores a `by=` argument instead of
splitting by group, and `pvc(..., by=..., df=<fixed>)` used to fail when
predicting on new data. Both are handled automatically by this package now,
so `pvc(x, by=<factor>)` just works as shown above.

## Handling Categorical Variables

### String Variables
R automatically one-hot encodes strings:
```python
# These are equivalent for string variables
site                # Automatic encoding
as.factor(site)    # Explicit encoding  
```

### Numeric Categories
For numeric codes that represent categories:
```python
# Wrong - treats as continuous
scanner_id  

# Correct - treats as categorical
as.factor(scanner_id)
```

## Multiple Parameter Formulas

```python
model <- gamlss(
    # Location parameter (mu)
    y ~ pvc(age, by = as.factor(sex)) + re(random=~1|as.factor(site)),
    
    # Scale parameter (sigma) 
    sigma.formula = ~ pvc(age) + re(random=~1|as.factor(site)),
    
    # Shape parameters
    nu.formula = ~ as.factor(sex),
    tau.formula = ~ 1,  # Constant
    
    family = SHASH()
)
```

## Best Practices

1. **Always specify main effects** when using interactions
2. **Use as.factor()** for categorical numeric variables  
3. **Model multiple parameters** when needed
4. **Start simple** then add complexity
5. **Check convergence** with complex formulas
