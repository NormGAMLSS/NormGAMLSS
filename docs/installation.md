# Installation and Setup

## Requirements

### Python Environment
Make sure you have Anaconda or Miniconda installed on your system.

Create a new conda environment:
```bash
conda create -n gamlss python=3.10.15
conda activate gamlss
```

Install required Python packages:
```bash
pip install -r requirements.txt
```

### R Requirements
Ensure R (>= 4.1.2) is installed with the gamlss package:

```r
install.packages("gamlss")
```

## Package Installation

[Add your specific installation instructions here]

## Verification

To verify your installation works correctly:

```python
from gamlass_main import Gamlss
import rpy2.robjects as robjects

# Test R connection
print("R version:", robjects.r['version']())
```
