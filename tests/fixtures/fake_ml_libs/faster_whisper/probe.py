"""Imports made while ``faster_whisper`` is being imported, in every form, with what each raised."""
import builtins
import importlib

results = {}


def _try(label, code):
    try:
        exec(code, {"importlib": importlib})
        results[label] = None
    except BaseException as exc:  # noqa: BLE001 - the test inspects it
        results[label] = [type(exc).__name__, getattr(exc, "name", None)]


_try("import_torch", "import torch")
_try("import_torch_nn", "import torch.nn")
_try("from_torch_import_nn", "from torch import nn")
_try("import_module_torch", "importlib.import_module('torch')")
_try("dunder_import_torch", "__import__('torch')")
_try("import_transformers", "import transformers")
_try("import_transformers_models", "import transformers.models")
_try("import_module_transformers", "importlib.import_module('transformers')")
_try("stdlib", "import colorsys")
_try("torchvision", "import torchvision")
_try("missing", "import fake_missing_pkg_xyz")
builtins._fake_probe = results
