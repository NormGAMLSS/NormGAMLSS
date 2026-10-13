"""
Old name of the package, kept so that existing code keeps working.

`gamlss_python` was renamed to `normgamlss` in version 0.2.0. Importing
`gamlss_python` (or any of its modules, e.g. `gamlss_python.utils`) gives the
same objects as `normgamlss` and shows a FutureWarning. Please change your
imports to `normgamlss`; this alias will be removed in a future release.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

warnings.warn(
    "The package 'gamlss_python' has been renamed to 'normgamlss'. "
    "Please replace 'gamlss_python' with 'normgamlss' in your imports; "
    "the old name will be removed in a future release.",
    FutureWarning, stacklevel=2)

try:
    import normgamlss as _new
except ImportError as e:
    raise ImportError(
        "gamlss_python is now an alias of normgamlss, which could not be "
        "imported. Reinstall the package from the repository root with "
        "'pip uninstall gamlss_python' and then 'pip install -e . --no-deps'.") from e

__version__ = _new.__version__
__all__ = list(_new.__all__)


def __getattr__(name):
    return getattr(_new, name)


class _AliasLoader(importlib.abc.Loader):
    # Returns the already-existing normgamlss.<module>, so both names give the
    # same module object (and therefore the same Gamlss class).
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    # Maps gamlss_python.<module> to normgamlss.<module>.
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(__name__ + "."):
            new_name = "normgamlss" + fullname[len(__name__):]
            if importlib.util.find_spec(new_name) is not None:
                return importlib.util.spec_from_loader(fullname, _AliasLoader(new_name))
        return None


sys.meta_path.insert(0, _AliasFinder())
