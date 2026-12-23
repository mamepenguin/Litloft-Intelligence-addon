"""SPEC-ADDON-234 I4 and the revision of SPEC-ADDON-229 I12: the server never imports ``whisperx``,
and the modules it loads (``app/workers/aligner.py`` and every module of ``app/helpers/`` except the
two backends ``blip_model.py`` and ``align_model.py``) import only the standard library, ``numpy``
and ``PIL`` (the addon's own modules aside), so the server never imports ``torch``,
``transformers`` or ``whisperx`` through them.

SPEC-ID: SPEC-ADDON-234
SPEC-ID: SPEC-ADDON-229

I4's last sentence (after a refine job and corrected utterances on a server with ONNX encoders in
use, ``libtorch`` is not mapped in PID 1) is R-5.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ADDON = Path(__file__).resolve().parents[1]
APP = ADDON / "app"
HELPERS = APP / "helpers"
ALIGNER = APP / "workers" / "aligner.py"
STDLIB = set(sys.stdlib_module_names)
ALLOWED_THIRD_PARTY = {"numpy", "PIL"}
FORBIDDEN_SERVER_MODULES = {"config", "database", "models", "workers", "main"}
HEAVY = {"torch", "transformers", "whisperx"}
BACKENDS = {"blip_model.py", "align_model.py"}
ENTRY_POINTS = {"__init__.py", "blip.py", "align.py"} | BACKENDS


def _imports(path: Path, *, top_level_only: bool = False) -> list[tuple[str, int, tuple[str, ...]]]:
    tree = ast.parse(path.read_text())
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    out = []
    for node in nodes:
        if isinstance(node, ast.Import):
            out.extend((a.name, 0, ()) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append((node.module or "", node.level, tuple(a.name for a in node.names)))
    return out


def _dynamic_import_names(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call):
            func = node.func
            callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if callee in {"import_module", "__import__"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    out.append(arg.value)
    return out


def _helper_files() -> list[Path]:
    assert HELPERS.is_dir()
    files = sorted(HELPERS.glob("*.py"))
    names = {f.name for f in files}
    assert {"__init__.py", "blip.py", "blip_model.py", "align.py", "align_model.py"} <= names, names
    return files


def _first_party(module: str, level: int) -> bool:
    return level == 1 or module == "app.helpers" or module.startswith("app.helpers.")


def test_spec_addon_234_I4_no_module_under_app_other_than_align_model_imports_whisperx_whatever_the_nesting():
    offenders = []
    for path in sorted(APP.rglob("*.py")):
        if path == HELPERS / "align_model.py":
            continue
        names = [m for m, level, _n in _imports(path) if level == 0] + _dynamic_import_names(path)
        offenders += [(str(path.relative_to(ADDON)), n) for n in names if n.split(".")[0] == "whisperx"]

    assert offenders == []
    assert (HELPERS / "align_model.py").is_file(), "the backend is the one module that imports whisperx"
    backend_names = [m for m, level, _n in _imports(HELPERS / "align_model.py") if level == 0]
    assert any(n.split(".")[0] == "whisperx" for n in backend_names + _dynamic_import_names(HELPERS / "align_model.py"))


def test_spec_addon_229_revises_I12_the_modules_the_server_loads_import_only_the_standard_library_numpy_and_pillow():
    checked = [f for f in _helper_files() if f.name not in BACKENDS] + [ALIGNER]

    offenders = []
    for path in checked:
        for module, level, _names in _imports(path):
            root = module.split(".")[0]
            if _first_party(module, level) or root == "app":
                continue
            if level == 0 and (root in STDLIB or root in ALLOWED_THIRD_PARTY):
                continue
            if level and not module:
                continue
            offenders.append((path.name, "." * level + module))
        offenders += [(path.name, n) for n in _dynamic_import_names(path) if n.split(".")[0] in HEAVY]

    assert offenders == []


def test_spec_addon_229_revises_I12_the_manager_of_the_alignment_helper_is_a_module_beside_the_entry_point_and_the_backend():
    managers = [f for f in _helper_files() if f.name not in ENTRY_POINTS and f.name != "manager.py"]

    assert managers, "the alignment helper's manager is a module of app/helpers/ (the spec leaves its name open)"


def test_spec_addon_229_revises_I12_the_aligner_worker_imports_neither_torch_nor_transformers_nor_whisperx():
    names = [m for m, _l, _n in _imports(ALIGNER)] + _dynamic_import_names(ALIGNER)

    assert [n for n in names if n.split(".")[0] in HEAVY] == []
    source = ALIGNER.read_text()
    assert "whisperx" not in "".join(
        line for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    )


def test_spec_addon_229_revises_I12_app_helpers_imports_nothing_of_the_server():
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


def test_spec_addon_229_revises_I12_no_module_the_server_loads_imports_the_alignment_backend():
    """The backend is the one place that names ``whisperx``; nothing the server imports reaches it."""
    server_loaded = [f for f in _helper_files() if f.name not in BACKENDS] + [ALIGNER]
    for path in server_loaded:
        assert [m for m, _l, _n in _imports(path) if m.split(".")[0] == "whisperx"] == []
        assert [n for n in _dynamic_import_names(path) if n.split(".")[0] == "whisperx"] == []
        assert [
            (m, names)
            for m, level, names in _imports(path)
            if (m in ("app.helpers.align_model",) or (level == 1 and m == "align_model") or (level == 1 and not m and "align_model" in names))
        ] == [], f"{path.name} imports the whisperx backend"


def test_spec_addon_234_I4_importing_the_manager_the_entry_point_and_the_aligner_loads_no_torch_transformers_or_whisperx():
    manager_modules = [f.stem for f in _helper_files() if f.stem not in {"__init__", "blip", "blip_model", "align_model"}]
    imports = ["app.helpers.blip", "app.workers.blip", "app.workers.aligner"] + [f"app.helpers.{m}" for m in manager_modules]
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in imports)
        + "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers', 'whisperx'))\n"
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
    assert "app.helpers.align" in imports and "app.workers.aligner" in imports


def test_spec_addon_234_I4_no_decode_span_remains_in_the_server():
    """I18: the in-process span decode is removed; the helper decodes the span."""
    from app.workers import aligner

    assert not hasattr(aligner, "decode_span")
    assert not hasattr(aligner, "_load_align_model")
    assert not hasattr(aligner, "_align_models")
    assert not hasattr(aligner, "_waveform_cache")


@pytest.mark.skip(reason="R-5 only: needs the real libraries and a server; libtorch mapped in PID 1 after a refine job and corrected utterances (I4)")
def test_spec_addon_234_I4_r5_libtorch_is_not_mapped_in_pid_1_after_refine_and_corrections():
    raise AssertionError("measured in R-5")
