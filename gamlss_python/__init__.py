# Package version
__version__ = "0.1.0"

# Public API of the package
__all__ = ["__version__", "Gamlss"]

def Gamlss(*args, **kwargs):
  """
  Lazy constructor for the main GAMLSS wrapper.

  This function defers importing rpy2 and initializing R
  until a GAMLSS model is actually created.

  Example
  -------
  from gamlss_python import Gamlss
  model = Gamlss(...)
  """
  from .gamlss_main import Gamlss as _Gamlss
  return _Gamlss(*args, **kwargs)