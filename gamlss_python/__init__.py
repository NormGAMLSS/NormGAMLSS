# Package version
__version__ = "0.1.0"

# Initialize rpy2 converters ONCE when package is imported
import rpy2.robjects.pandas2ri as pandas2ri
import rpy2.robjects.numpy2ri as numpy2ri

# Activate converters (only happens once per Python session)
pandas2ri.activate()
numpy2ri.activate()

# Public API of the package
__all__ = ["__version__", "Gamlss"]

def Gamlss(*args, **kwargs):
    """
    Lazy constructor for the main GAMLSS wrapper.
    """
    from .gamlss_main import Gamlss as _Gamlss
    return _Gamlss(*args, **kwargs)