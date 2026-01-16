# Installation Guide

This guide walks you through setting up the GAMLSS Python package and its dependencies.

## Prerequisites

- **Python**: 3.8 or higher (3.10+ recommended)
- **R**: Version 4.1.2 or higher  
- **Operating System**: Windows, macOS, or Linux

## Step 1: Python Environment Setup

### Create Conda Environment (Recommended)

```bash
# Create new conda environment
conda create -n gamlss python=3.10.15
conda activate gamlss
```

### Alternative: Virtual Environment
```bash
# Create virtual environment  
python -m venv gamlss_env
# Activate (Windows)
gamlss_env\Scripts\activate
# Activate (macOS/Linux)  
source gamlss_env/bin/activate
```

## Step 2: Install Python Dependencies

### Using requirements.txt
```bash
pip install -r requirements.txt
```

### Manual Installation
If you don't have the requirements.txt file:

```bash
# Core dependencies
pip install numpy pandas scipy matplotlib
pip install jupyter ipython

# R integration
pip install rpy2

# Optional: For brain visualization
pip install nilearn

# Optional: For parallel processing optimization
pip install multiprocessing
```

## Step 3: R Installation and Setup

### Install R
- **Windows**: Download from [CRAN](https://cran.r-project.org/bin/windows/base/)
- **macOS**: Download from [CRAN](https://cran.r-project.org/bin/macosx/) or use `brew install r`
- **Linux (Ubuntu/Debian)**: `sudo apt-get install r-base r-base-dev`

### Install Required R Packages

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

## Step 4: Verify Installation

### Test Python-R Integration

Create a test script `test_installation.py`:

```python
import numpy as np
import pandas as pd
import rpy2.robjects as robjects
from rpy2.robjects.packages import importr

# Test R connection
print("R version:", robjects.r('R.version.string')[0])

# Test GAMLSS package
try:
    gamlss = importr('gamlss')
    print("✅ GAMLSS R package loaded successfully")
except Exception as e:
    print("❌ Error loading GAMLSS:", e)

# Test basic R functionality
result = robjects.r('1 + 1')[0]
print(f"✅ Basic R computation works: 1 + 1 = {result}")

print("🎉 Installation successful!")
```

Run the test:
```bash
python test_installation.py
```

Expected output:
```
R version: R version 4.x.x (...)
✅ GAMLSS R package loaded successfully  
✅ Basic R computation works: 1 + 1 = 2.0
🎉 Installation successful!
```

## Step 5: Download GAMLSS Python Package

### Option 1: Clone from Repository
```bash
git clone https://github.com/nsharma3150/GAMLSS-python
cd GAMLSS-python
```

### Option 2: Download Package Files
Download and extract the package files to your working directory. The main package is organized in the `functions/` directory with:
- `functions/gamlss_main.py` - Core GAMLSS class
- `functions/utils.py` - Utility functions
- `functions/model_utils.py` - Model comparison tools
- `functions/site_transfer_utils.py` - Multi-site transfer functions
- `functions/__init__.py` - Package initialization


### Step 6: Install the Package

To make the package importable from anywhere, install it in editable mode from the repository root:
```bash
cd GAMLSS-python
pip install -e .
```

This allows you to import the package without needing to manually set Python paths:
```python
from functions import Gamlss
from functions.gamlss_main import *
from functions.utils import *
from functions.model_utils import *
from functions.site_transfer_utils import *

```

**Note:** After installation, restart your Python kernel or Jupyter notebook to recognize the new package.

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

### Issue: R packages not found
```python
# Set R library path explicitly
import os
os.environ["R_LIBS_USER"] = "/path/to/R/library"
```

### Issue: Graphics/plotting problems
```bash
# Install additional system dependencies
# Ubuntu/Debian:
sudo apt-get install libcairo2-dev libxt-dev

# macOS:
brew install cairo
```

### Issue: Permission errors
```bash
# Install packages in user directory
pip install --user <package_name>
```

## Environment Configuration

### For Jupyter Notebooks
```bash
# Install kernel for your environment
python -m ipykernel install --user --name gamlss --display-name "GAMLSS Python"

# Start Jupyter
jupyter notebook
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

## Verification Checklist

Before proceeding, ensure:

- [ ] Python environment activated
- [ ] All Python packages installed without errors
- [ ] R installed and accessible
- [ ] GAMLSS R package loads without errors  
- [ ] Test script runs successfully
- [ ] GAMLSS Python files downloaded/cloned

## Next Steps

Once installation is complete:
1. 📖 Try the [Quick Start Guide](quick_start.md) for a 5-minute tutorial
2. 📊 Work through the [Data Setup](data_and_setup_theory.md) chapter
3. 🔧 Review [Troubleshooting](troubleshooting.md) if you encounter issues

## Getting Help

If you encounter installation issues:
1. Check the [Troubleshooting Guide](troubleshooting.md)
2. Verify all prerequisites are met
3. Try the installation steps in a fresh environment
4. Consult the rpy2 and R documentation for system-specific issues

Remember: A successful installation is crucial for everything that follows, so take time to verify each step works correctly!
