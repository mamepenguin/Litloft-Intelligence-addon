"""SPEC-ADDON-228 / SPEC-ADDON-229 I12: the server loads ``app/workers/blip.py`` and the manager in
``app/helpers/``, so neither may import ``torch`` or ``transformers``, directly or through a
lazy import, and ``app/helpers/`` imports nothing of the server (``app.config``,
``app.database``, ``app.models``, ``app.workers``, ``app.main``): the helper entry point runs in
another process and must not pull the server's modules or settings into it.

I1 (the server has imported no ``torch`` after a caption, and ``libtorch`` is not mapped) needs the
real libraries and is measured in R-5."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
APP = ADDON / "app"
HELPERS = APP / "helpers"
BLIP_WORKER = APP / "workers" / "blip.py"
STDLIB = set(sys.stdlib_module_names)
ALLOWED_THIRD_PARTY = {"numpy", "PIL"}
FORBIDDEN_SERVER_MODULES = {"config", "database", "models", "workers", "main"}
HEAVY = {"torch", "transformers"}


def _imports(path: Path, *, top_level_only: bool = False) -> list[tuple[str, int, tuple[str, ...]]]:
    """(module, relative level, imported names) of every import statement of the file."""
    tree = ast.parse(path.read_text())
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    out = []
    for node in nodes:
        if isinstance(node, ast.Import):
            out.extend((a.name, 0, ()) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append((node.module or "", node.level, tuple(a.name for a in node.names)))
    return out


def _helper_files() -> list[Path]:
    assert HELPERS.is_dir(), f"{HELPERS} is the new package of SPEC-ADDON-229"
    files = sorted(HELPERS.glob("*.py"))
    names = {f.name for f in files}
    assert {"__init__.py", "blip.py", "blip_model.py"} <= names, names
    return files


def _is_first_party_helper_import(module: str, level: int) -> bool:
    return level == 1 or module == "app.helpers" or module.startswith("app.helpers.")


def test_spec_addon_229_i12_the_helpers_package_exists_with_the_entry_point_and_the_backend():
    files = _helper_files()

    manager_candidates = [f for f in files if f.name not in {"__init__.py", "blip.py", "blip_model.py"}]
    assert manager_candidates, "the manager is a module of app/helpers/ beside the entry point and the backend"


def test_spec_addon_229_i12_the_modules_the_server_loads_import_only_the_standard_library_numpy_and_pillow():
    checked = [f for f in _helper_files() if f.name not in {"blip_model.py", "align_model.py"}]

    offenders = []
    for path in checked:
        for module, level, _names in _imports(path):
            root = module.split(".")[0]
            if _is_first_party_helper_import(module, level):
                continue
            if level == 0 and (root in STDLIB or root in ALLOWED_THIRD_PARTY):
                continue
            offenders.append((path.name, "." * level + module))

    assert offenders == []


def test_spec_addon_229_i12_the_blip_worker_imports_neither_torch_nor_transformers_nor_any_unlisted_library():
    offenders = []
    for module, level, _names in _imports(BLIP_WORKER):
        root = module.split(".")[0]
        if level or root in STDLIB or root in ALLOWED_THIRD_PARTY or root == "app":
            continue
        offenders.append(module)

    assert offenders == []
    assert not [m for m, _l, _n in _imports(BLIP_WORKER) if m.split(".")[0] in HEAVY]


def test_spec_addon_229_i12_app_helpers_imports_nothing_of_the_server():
    offenders = []
    for path in _helper_files():
        for module, level, names in _imports(path):
            parts = module.split(".")
            if level == 0 and parts[0] == "app":
                if len(parts) > 1 and parts[1] in FORBIDDEN_SERVER_MODULES:
                    offenders.append((path.name, module))
                if len(parts) == 1 and set(names) & FORBIDDEN_SERVER_MODULES:
                    offenders.append((path.name, f"from app import {', '.join(names)}"))
            elif level >= 2:
                if (not module and set(names) & FORBIDDEN_SERVER_MODULES) or (
                    module and parts[0] in FORBIDDEN_SERVER_MODULES
                ):
                    offenders.append((path.name, f"{'.' * level}{module} {names}"))

    assert offenders == []


def test_spec_addon_229_i12_the_backend_imports_torch_and_transformers_lazily_not_at_the_top_of_the_module():
    backend = HELPERS / "blip_model.py"
    assert backend.is_file()

    top = [m for m, _l, _n in _imports(backend, top_level_only=True) if m.split(".")[0] in HEAVY]
    anywhere = [m for m, _l, _n in _imports(backend) if m.split(".")[0] in HEAVY]

    assert top == [], "the backend is the only module that imports them, inside a function"
    assert anywhere, "the backend is where torch and transformers are imported"


def test_spec_addon_229_i12_importing_the_manager_the_entry_point_and_the_blip_worker_loads_no_torch_or_transformers():
    manager_modules = [f.stem for f in _helper_files() if f.stem not in {"__init__", "blip", "blip_model"}]
    imports = ["app.helpers.blip", "app.workers.blip"] + [f"app.helpers.{m}" for m in manager_modules]
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in imports)
        + "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers'))\n"
        "print('LOADED', loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ADDON,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
