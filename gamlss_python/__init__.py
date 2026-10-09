# Public API of the package
__all__ = ["__version__", "Gamlss"]

__version__ = "0.1.0"


def __getattr__(name):
    """
    Lazy access to the main GAMLSS wrapper class: `from gamlss_python import
    Gamlss` returns the real class (so Gamlss.load_model(...) and isinstance()
    work), while `import gamlss_python` alone still does not load rpy2/R.
    """
    if name == "Gamlss":
        from .gamlss_main import Gamlss
        return Gamlss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
