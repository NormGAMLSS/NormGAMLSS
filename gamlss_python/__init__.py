# __version__ = "0.1.0"

# Public API of the package
__all__ = ["__version__", "Gamlss"]

__version__ = "0.1.0"

def Gamlss(*args, **kwargs):
    """
    Lazy constructor for the main GAMLSS wrapper.
    """
    from .gamlss_main import Gamlss as _Gamlss
    return _Gamlss(*args, **kwargs)