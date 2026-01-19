# Installation Guide

This guide walks you through setting up the GAMLSS Python package and its dependencies.

## Prerequisites

- **Python**: 3.8 or higher (3.10+ recommended)
- **R**: Version 4.1.2 or higher
- **Operating System**: Windows, macOS, or Linux

---

## Installation Method 1: Recommended - Conda Environment

This method ensures R, Python, and rpy2 are all compatible and from the same source, preventing crashes.

### Step 1: Download GAMLSS Python Package

```bash
git clone https://github.com/nsharma3150/GAMLSS-python
cd GAMLSS-python
```

### Step 2: Create Conda Environment

```bash
# Create conda environment from provided file
conda env create -f environment.yml
conda activate gamlss
```

This installs:
- Python 3.10
- R and rpy2 from conda-forge (ensuring compatibility)
- All required Python packages (numpy, pandas, scipy, matplotlib, etc.)

### Step 3: Install the Package

```bash
python -m pip install -e . --no-deps
```

**Note:** The `--no-deps` flag prevents pip from reinstalling dependencies that conda already provided.

### Step 4: Install R GAMLSS Package

```bash
R -q -e "install.packages('gamlss', repos='https://cloud.r-project.org')"
```

Install additional R packages (optional):
```r
# In R console or via command:
R -q -e "install.packages(c('gamlss.dist', 'gamlss.add', 'gamlss.mx'), repos='https://cloud.r-project.org')"
```

### Step 5: (Optional) Jupyter Support

If you want to use the package in Jupyter notebooks:

```bash
python -m ipykernel install --user --name gamlss --display-name "Python (gamlss)"
```

Start Jupyter:
```bash
jupyter notebook
```

### Step 6: Verify Installation

```bash
python -c "import gamlss_python; print(gamlss_python.__file__)"
python -c "import rpy2.robjects as ro; print(ro.r('R.version.string'))"
python -c "from gamlss_python import Gamlss; print('✅ Gamlss import OK')"
```

Expected output:
```
/path/to/gamlss_python/__init__.py
R version 4.x.x (...)
✅ Gamlss import OK
```

---

## Installation Method 2: Alternative - Existing Environment

If you already have a working Python environment with rpy2 installed and compatible with your system R.

### Prerequisites for This Method

- Python 3.8+ environment already set up
- rpy2 already installed and working
- R 4.1.2+ installed on your system
- **Important:** Your rpy2 must be compatible with your R installation

### Step 1: Download Package

```bash
git clone https://github.com/nsharma3150/GAMLSS-python
cd GAMLSS-python
```

### Step 2: Activate Your Environment

```bash
# Activate your existing conda environment
conda activate your_env

# Or activate your virtual environment
source your_venv/bin/activate  # macOS/Linux
# or
your_venv\Scripts\activate  # Windows
```

### Step 3: Install the Package

```bash
pip install -e .
```

This will install the package and any missing dependencies.

### Step 4: Install R Packages

Open R or RStudio and run:

```r
# Essential packages
install.packages("gamlss")
install.packages("gamlss.dist")
install.packages("gamlss.add")

# Optional: Additional distributions and tools
install.packages(c("gamlss.mx", "gamlss.tr", "gamlss.cens"))

# Verify installation
library(gamlss)
```

### Step 5: Verify Installation

Create and run a test script `test_installation.py`:

```python
import numpy as np
import pandas as pd
import rpy2.robjects as robjects
from rpy2.robjects.packages import importr

# Test R connection
print("R version:", robjects.r('R.version.string')[0])

# Test GAMLSS R package
try:
    gamlss = importr('gamlss')
    print("✅ GAMLSS R package loaded successfully")
except Exception as e:
    print("❌ Error loading GAMLSS:", e)

# Test gamlss_python package
try:
    from gamlss_python import Gamlss
    print("✅ gamlss_python package imported successfully")
except Exception as e:
    print("❌ Error importing gamlss_python:", e)

# Test basic R functionality
result = robjects.r('1 + 1')[0]
print(f"✅ Basic R computation works: 1 + 1 = {result}")

print("🎉 Installation successful!")
```

Run the test:
```bash
python test_installation.py
```

### Step 6: Restart Python Kernel

If using Jupyter notebooks, **restart the kernel** to recognize the new package.

**Note:** If you encounter rpy2 compatibility issues with this method, use the recommended conda environment method (Method 1) instead.

---

## Package Structure

After installation, the package is organized as:
```
GAMLSS-python/
├── gamlss_python/              # Main package directory
│   ├── __init__.py            # Package initialization
│   ├── gamlss_main.py         # Core GAMLSS class
│   ├── utils.py               # Utility functions
│   ├── model_utils.py         # Model comparison tools
│   └── site_transfer_utils.py # Multi-site transfer functions
├── docs/                       # Documentation
├── environment.yml             # Conda environment specification
└── pyproject.toml             # Package configuration
```

## Using the Package

After installation, import the package:

```python
from gamlss_python import Gamlss
from gamlss_python.utils import *
from gamlss_python.model_utils import *

# Create and fit a model
model = Gamlss('my_model', ['age', 'sex'], 'outcome')
```

---

## Troubleshooting Common Issues

### Issue: rpy2 installation fails

**Windows**:
```bash
# May need Visual Studio build tools
pip install --upgrade setuptools wheel
pip install rpy2
```

**macOS**:
```bash
# May need Xcode command line tools
xcode-select --install
pip install rpy2
```

**Linux**:
```bash
# May need additional packages
sudo apt-get install r-base-dev python3-dev
pip install rpy2
```

**Best solution:** Use Method 1 (conda environment) to avoid these issues.

### Issue: R packages not found

```python
# Set R library path explicitly in your Python code
import os
os.environ["R_LIBS_USER"] = "/path/to/R/library"
```

Or in bash:
```bash
export R_LIBS_USER=/path/to/R/library
```

### Issue: Graphics/plotting problems

```bash
# Install additional system dependencies
# Ubuntu/Debian:
sudo apt-get install libcairo2-dev libxt-dev

# macOS:
brew install cairo
```

### Issue: "Conversion rules for rpy2.robjects appear to be missing"

This usually means rpy2 converters aren't initialized. The package handles this automatically, but if you see this error:

1. Restart your Python kernel
2. Make sure you're importing from `gamlss_python` (not trying to import modules directly)
3. Check that you installed correctly: `pip list | grep gamlss`

### Issue: Mixing system R with conda Python

**Symptoms:** Crashes, segmentation faults, especially in Jupyter

**Solution:** Use Method 1 (conda environment) which installs both R and Python from conda-forge.

### Issue: Permission errors

```bash
# Install packages in user directory
pip install --user <package_name>
```

---

## Environment Configuration

### For Jupyter Notebooks

```bash
# Install kernel for your environment
python -m ipykernel install --user --name gamlss --display-name "Python (gamlss)"

# Start Jupyter
jupyter notebook

# In Jupyter: Kernel → Change Kernel → Python (gamlss)
```

### Setting Environment Variables

If needed, set these in your environment:

```bash
# Linux/macOS (.bashrc or .zshrc)
export R_HOME=/usr/local/lib/R
export R_LIBS_USER=/path/to/R/library

# Windows (Command Prompt)
set R_HOME=C:\Program Files\R\R-4.x.x
set R_LIBS_USER=C:\path\to\R\library
```

---

## Verification Checklist

Before proceeding, ensure:

- [ ] Python environment activated
- [ ] All Python packages installed without errors
- [ ] R installed and accessible
- [ ] GAMLSS R package loads without errors
- [ ] gamlss_python package imports successfully
- [ ] Test script runs successfully

---

## Which Installation Method Should I Use?

| Situation | Recommended Method |
|-----------|-------------------|
| Fresh installation | ✅ Method 1 (Conda) |
| Working environment with compatible rpy2 | ✅ Method 2 (pip) |
| Experiencing rpy2 crashes | ✅ Method 1 (Conda) |
| Using Jupyter notebooks | ✅ Method 1 (Conda) |
| System R + pip causing issues | ✅ Method 1 (Conda) |
| Quick installation on denBi server | ✅ Method 1 (Conda) |

---

## Next Steps

Once installation is complete:

1. 📖 Try the [Quick Start Guide](quick_start.md) for a 5-minute tutorial
2. 📊 Work through the [Data Setup](data_and_setup_theory.md) chapter
3. 🔧 Review [Troubleshooting](troubleshooting.md) if you encounter issues

## Getting Help

If you encounter installation issues:

1. Check the [Troubleshooting Guide](troubleshooting.md)
2. Verify all prerequisites are met
3. Try Method 1 (conda environment) if Method 2 fails
4. Ensure you restart Python/Jupyter kernel after installation
5. Consult the rpy2 and R documentation for system-specific issues

Remember: A successful installation is crucial for everything that follows, so take time to verify each step works correctly!