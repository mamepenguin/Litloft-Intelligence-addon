"""SPEC-ADDON-221: the server imports ``app/encoders``, so no module there may pull a heavy
library at import time, and the build child accepts only the part this phase builds."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
ENCODERS = APP / "encoders"
PHASE_MODULES = ("__init__", "store", "text", "probes", "runner", "build", "_real")
HEAVY = ("torch", "transformers", "sentence_transformers", "onnx", "onnxruntime", "tokenizers", "ml_dtypes")


def _top_level_imports(tree: ast.Module) -> list[str]:
    names: list[str] = []

    def walk(body):
        for node in body:
            if isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                walk(node.body)
                for extra in ("orelse", "finalbody"):
                    walk(getattr(node, extra, []))
                for handler in getattr(node, "handlers", []):
                    walk(handler.body)

    walk(tree.body)
    return names


@pytest.mark.parametrize("module", PHASE_MODULES)
def test_spec_addon_221_the_module_exists_and_imports_no_heavy_library_at_the_top(module):
    path = ENCODERS / f"{module}.py"

    assert path.is_file(), f"{path} is a module of this phase"
    imported = _top_level_imports(ast.parse(path.read_text()))
    heavy = [n for n in imported if n.split(".")[0] in HEAVY]
    assert heavy == []


def test_spec_addon_221_importing_the_server_side_modules_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import app.encoders.store, app.encoders.text, app.encoders.probes\n"
        "import app.encoders.runner, app.encoders._real\n"
        f"heavy = {HEAVY!r}\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] in heavy]\n"
        "print('LOADED', loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], cwd=APP.parent, capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("part", ["siglip-text", "siglip-vision", "unknown"])
def test_spec_addon_221_the_build_child_refuses_a_part_this_phase_does_not_build(tmp_path, part):
    out = tmp_path / ".tmp-x-1"
    refused_out = tmp_path / ".tmp-y-1"
    isolated = {
        **os.environ,
        "INTELLIGENCE_DATA_DIR": str(tmp_path / "data"),
        "HOMEVAULT_DB_PATH": str(tmp_path / "hv.db"),
        "HF_HUB_OFFLINE": "1",
    }
    accepted = subprocess.run(
        [sys.executable, "-m", "app.encoders.build", "--part", "text", "--model", "cl-nagoya/ruri-v3-30m", "--out", str(out)],
        cwd=APP.parent,
        env=isolated,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "No module named 'app" not in accepted.stderr
    assert "invalid choice" not in accepted.stderr
    assert "unrecognized arguments" not in accepted.stderr

    refused = subprocess.run(
        [sys.executable, "-m", "app.encoders.build", "--part", part, "--model", "cl-nagoya/ruri-v3-30m", "--out", str(refused_out)],
        cwd=APP.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert "No module named 'app" not in refused.stderr
    assert refused.returncode != 0
    assert not refused_out.exists()
