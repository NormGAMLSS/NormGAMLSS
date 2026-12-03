# Convergence Problems

GAMLSS models may fail to converge when the optimization algorithm cannot find a stable solution. This systematic guide helps you diagnose and fix convergence issues step by step.

## Step 1: Check if Your Model Actually Converged

**Always start here** - some might assume convergence failed when it actually succeeded:

```python
# Check convergence status first
converged = robjects.r[model_name].rx2('converged')[0]
print(f"Model converged: {converged}")

# If True: your model is fine, no convergence issues
# If False: continue with troubleshooting below
```

## Step 2: Handle Runtime/NaN Errors

**If you get NaN errors or runtime errors** but your data has no actual NaN values, this usually indicates **formula complexity issues**.

**Quick fix - start ultra-simple:**

```python
# Simplest possible GAMLSS model
gamlss_model.fit(
    r_code="""
    model <- gamlss(y ~ age + as.factor(sex),
                   family = NO(),           # Gaussian distribution  
                   method = RS(100))        # No sigma/nu/tau modeling
    """,
    data=df
)
```

**If this simple model works**, gradually add complexity:
1. Add more predictors: `y ~ age + as.factor(sex) + as.factor(site)`
2. Add sigma modeling: `sigma.formula = ~ age`  
3. Switch to SHASH: `family = SHASH()`
4. Add random effects: `re(random=~1|as.factor(site))`

## Step 3: Increase Iterations

**Many convergence issues resolve with more iterations or a different method:**

```python
# The default is RS(20), often too few for SHASH
method = RS(300)          # more RS iterations
method = mixed(10, 100)   # 10 RS iterations, then up to 100 CG iterations
```

**Note:** RS(100) means at most 100 iterations. Neither more RS iterations nor `mixed()` always
wins: on a toy SHASH model RS(300) needed 207 iterations and `mixed(10, 100)` 47, while on the
Quick Start data RS converged in 56 and `mixed(10, 100)` did not converge. Check `converged`
after each.

### When the fit stops at the iteration limit

`converged = False` means the fitting stopped at the maximum number of cycles, not necessarily
that the fit is wrong. Scale and shape parameters often lie on a flat likelihood, where the
algorithm keeps creeping while the fitted distribution barely changes.

1. Refit with more cycles. Often this is enough.
2. If it still does not converge, compare the two fits. If the z-scores are practically the
   same, the fit has settled and can be used. Scale and shape coefficients may still move
   together, so do not interpret them on their own.
3. If the z-scores change noticeably, or the global deviance goes up and down instead of
   steadily down, do not use the fit. Simplify the model; for site transfer, use a larger
   calibration sample or adjust `mu` only (`params_to_adjust=['mu']`).

Slow convergence is common and usually harmless with larger samples. With small samples,
especially when all four parameters are adjusted, a fit that does not converge is more often
really unstable, so the comparison in step 2 matters most there.

For site transfer, the same settings select the same calibration subjects, so the two fits can
be compared directly. Use a separate `save_folder` for each, because the adjustment model's
file name does not include the number of iterations:

```python
import numpy as np
from normgamlss.site_transfer_utils import site_transfer

settings = dict(main_model_path=main_model_path, main_traindata=train_data1, df2=test_data1,
                new_site="S1", selected_site="S2", sample_size=0.2, y_val=y_val, x_vals=x_vals)
first = site_transfer(**settings, iterations=200, save_folder="transfer_first")
if not first.converged:
    second = site_transfer(**settings, iterations=500, save_folder="transfer_second")
    same_subjects = list(first.train_set_index) == list(second.train_set_index)
    z_change = np.abs(np.asarray(first.z_scores_heldout) - np.asarray(second.z_scores_heldout))
    print(f"Same calibration subjects: {same_subjects}; second fit converged: {second.converged}; "
          f"largest z-score change: {np.nanmax(z_change):.4f}")
```

## Step 4: Check Data Scaling Issues

**If model still won't converge, or R reports numerical errors, check variable ranges.**
Large values on their own are not usually the problem: in a toy test, an outcome around 9,500
and a predictor around 60,000 converged in the same number of iterations as their rescaled
versions, with the same z-scores. Rescaling is a cheap thing to try, not a guaranteed fix.

```python
# Essential diagnosis - first examine your data scales  
print(df[['age', 'income', 'brain_volume', 'target_thickness']].describe())
```

**Look for large range differences in the output:**
```
              age       income  brain_volume  target_thickness
count       1000         1000          1000              1000
mean          45        55000          1100             9500
std           15        20000           200             1200
min           18        30000           600             7800
max           80        90000          1400            12000
```

**🚨 Identify the Problem:** Compare the ranges across variables:
- `age`: 18-80 (range ~60)
- `brain_volume`: 600-1400 (range ~800) 
- `income`: 30,000-90,000 (range ~60,000) ← **1000x larger than age**
- `target_thickness`: 7,800-12,000 (range ~4,200) ← **70x larger than age**

**Rule of thumb:** When variables differ by 100x or more in range, scaling may help numerical stability.

### Simple Scaling Solution

```python
# Apply scaling based on the actual range differences identified above
df['income_k'] = df['income'] / 1000          # 55,000 → 55 (1000x difference)
df['thickness_h'] = df['target_thickness'] / 100  # 9,500 → 95 (100x difference)

# Keep well-scaled variables unchanged
# age (18-80), brain_volume (600-1400) are already in reasonable ranges

# Verify scaling worked - ranges should now be similar
print(df[['age', 'income_k', 'brain_volume', 'thickness_h']].describe())
```

### ⚠️ Critical: Consistency with Test Data

**Always apply identical scaling to test data:**

```python
# MUST apply same scaling to test data
test_data['income_k'] = test_data['income'] / 1000
test_data['thickness_h'] = test_data['target_thickness'] / 100

# Use scaled variables consistently
x_vals = ['age', 'income_k', 'brain_volume']  
y_val = 'thickness_h'  # Using scaled target

# Fit model with scaled variables
gamlss_model = Gamlss('scaled_model', x_vals, y_val)
gamlss_model.fit(r_code, df)

# Make predictions with same scaled test data  
predictions = gamlss_model.predict_all(test_data, df)
```

### Quick Scaling Guidelines

**First, check your data ranges using `df.describe()`, then apply these rules:**

| Range Difference | Action | Example |
|------------------|--------|---------|
| 1000x+ larger | ÷ 1,000 or ÷ 10,000 | Income: 55,000 → 55 |
| 100x larger | ÷ 100 | Thickness: 9,500 → 95 |
| 10x larger | ÷ 10 | Large measures: 500 → 50 |
| 0.1x smaller | × 10 | Small decimals: 0.05 → 0.5 |
| 0.01x smaller | × 100 | Tiny values: 0.005 → 0.5 |
| Similar range (1-10x) | Keep as-is | Age, education years |
| Binary (0-1) | Keep as-is | Sex, affected status |

**Key principle:** Aim for all variables to have similar ranges (within 10x of each other) for optimal numerical stability.

## Step 5: Model Structure Simplification

**If scaling doesn't help, simplify the model structure:**

### Start Simple, Add Complexity Gradually

```python
# Step 1: Basic linear model (should always converge)
model <- gamlss(y ~ age + as.factor(sex) + as.factor(site),
               family = NO(),
               method = RS(300))

# Step 2: Add smoothing
model <- gamlss(y ~ pvc(age) + as.factor(sex) + as.factor(site),
               family = NO(),
               method = RS(300))

# Step 3: Model sigma parameter  
model <- gamlss(y ~ pvc(age) + as.factor(sex) + as.factor(site),
               sigma.formula = ~ age + as.factor(site),
               family = NO(),
               method = RS(300))

# Step 4: Switch to more complex distribution
model <- gamlss(y ~ pvc(age) + as.factor(sex) + as.factor(site),
               sigma.formula = ~ age + as.factor(site),
               family = SHASH(),
               method = RS(300))

# Step 5: Add random effects (most complex)
model <- gamlss(y ~ pvc(age) + as.factor(sex) + re(random=~1|as.factor(site)),
               sigma.formula = ~ age + as.factor(site),
               family = SHASH(),
               method = RS(300))
```

### Distribution Family Options

**Try simpler distributions if SHASH fails:**

```python
family = NO()     # Gaussian (2 parameters) - start here
family = GA()     # Gamma (2 parameters, positive outcomes only)  
family = BCT()    # Box-Cox t (4 parameters, positive outcomes only)
family = SHASH()  # Most flexible (4 parameters) - end goal
```

## Step 6: Algorithm Alternatives

**If RS() doesn't work, try different optimization:**

```python
method = mixed(10, 100)   # 10 RS iterations, then up to 100 CG iterations
```

CG on its own is not recommended: in a toy SHASH test `CG(50)` diverged (global deviance in
the millions), while RS and `mixed()` converged.

## Data Quality Diagnostics

```python
# Check for data issues that prevent convergence
print("Missing values:", df.isnull().sum().sum())
print("Infinite values:", np.isinf(df.select_dtypes(include=[np.number])).sum().sum())

# Check for extreme outliers
for col in ['age', 'income_k', 'thickness_h']:
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    print(f"{col}: {len(outliers)} outliers detected")

# Check categorical variable balance
print("\nSite distribution:")
print(df['site'].value_counts())
```

## Complete Troubleshooting Workflow

```python
# 1. Check convergence status
converged = robjects.r[model_name].rx2('converged')[0]
if converged:
    print("✅ Model already converged successfully!")
else:
    print("❌ Convergence failed - starting troubleshooting...")

# 2. Try more iterations first
gamlss_model.fit(
    r_code="""
    model <- gamlss(y ~ pvc(age) + as.factor(sex) + as.factor(site),
                   sigma.formula = ~ age,
                   family = SHASH(),
                   method = RS(500))  # Increased iterations
    """,
    data=df
)

# 3. If still failing, check and fix scaling
print("Checking variable ranges:")
print(df[['age', 'income', 'brain_thickness']].describe())

# Apply scaling based on actual range differences
df['income_k'] = df['income'] / 1000  # If 1000x difference
df['thickness_h'] = df['brain_thickness'] / 100  # If 100x difference

# 4. Apply same scaling to test data consistently
test_data['income_k'] = test_data['income'] / 1000  
test_data['thickness_h'] = test_data['brain_thickness'] / 100

# 5. Retry with scaled data
y_val = 'thickness_h'
x_vals = ['age', 'income_k', 'site']

gamlss_model = Gamlss('final_model', x_vals, y_val)
gamlss_model.fit(
    r_code="""
    model <- gamlss(y ~ pvc(age) + income_k + as.factor(site),
                   sigma.formula = ~ age + as.factor(site),
                   family = SHASH(),
                   method = RS(400))
    """,
    data=df
)

# 6. Verify final convergence
converged = robjects.r[gamlss_model.model_name].rx2('converged')[0]
print(f"Final convergence status: {converged}")
```

## Interpretation with Scaled Variables

### For Predictor Variables (X)
- **No interpretation changes needed** - coefficients adjust automatically
- Statistical significance remains identical

### For Target Variables (Y)
- **Simplest approach:** Keep results in scaled units
- **Label plots clearly:** "Brain Thickness (÷100 units)" or "Thickness /100"

```python
# Z-scores and centiles work normally with scaled data
z_scores = gamlss_model.z_score(test_data, df)   # uses the model's own family
gamlss_model.plot_z_scores(test_data, df, x_var='age', x_var_name='Age')
# Y-axis shows scaled values - note this in interpretation
```

## When All Else Fails

1. **Test with data subset**: Use 200-500 rows to isolate the issue
2. **Check R console output**: Look for specific error messages
3. **Remove random effects**: Use `as.factor(site)` instead of `re(random=~1|as.factor(site))`
4. **Use simplest distribution**: Start with `family=NO()` 
5. **Remove all smoothing**: Use `age` instead of `pvc(age)`

## Key Success Principles

- **Check convergence status first** - don't assume failure
- **Start simple, add complexity gradually** - build up from basic model
- **Use enough iterations, or mixed()** - check `converged` after each
- **If you rescale, scale consistently** - apply identical transformations to train and test data
- **Keep interpretations in scaled units** - much simpler than converting back

In our tests, the number of iterations and the fitting method mattered most; rescaling large
values did not change convergence. Working through this checklist in order (convergence
status, formula complexity, iterations and method, scaling, model structure) covers most cases.