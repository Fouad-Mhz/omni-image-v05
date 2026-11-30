"""Import every module given on the command line; exit 1 on the first failure."""
import importlib
import sys

for m in sys.argv[1:]:
    mod = importlib.import_module(m)
    print("import ok:", m, getattr(mod, "__version__", ""))
