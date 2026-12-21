"""SPEC-ADDON-222: the server imports ``app/encoders``, so the module this phase adds may not
pull a heavy library at import time, and the build child accepts the parts this phase adds."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
ENCODERS = APP / "encoders"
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


def test_spec_addon_222_the_siglip_module_exists_and_imports_no_heavy_library_at_the_top():
    path = ENCODERS / "siglip.py"

    assert path.is_file(), f"{path} is a module of this phase"
    heavy = [n for n in _top_level_imports(ast.parse(path.read_text())) if n.split(".")[0] in HEAVY]
    assert heavy == []


def test_spec_addon_222_importing_the_server_side_modules_with_siglip_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import app.encoders.store, app.encoders.text, app.encoders.siglip, app.encoders.probes\n"
        "import app.encoders.runner, app.encoders._real\n"
        f"heavy = {HEAVY!r}\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] in heavy]\n"
        "print('LOADED', loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )

    result = subprocess.run([sys.executable, "-c", code], cwd=APP.parent, capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("part", ["siglip-text", "siglip-vision"])
def test_spec_addon_222_the_build_child_accepts_the_siglip_parts(tmp_path, part):
    out = tmp_path / f".tmp-{part}-1"
    isolated = {
        **os.environ,
        "INTELLIGENCE_DATA_DIR": str(tmp_path / "data"),
        "HOMEVAULT_DB_PATH": str(tmp_path / "hv.db"),
        "HF_HUB_OFFLINE": "1",
    }

    result = subprocess.run(
        [sys.executable, "-m", "app.encoders.build", "--part", part, "--model", "llm-jp/waon-siglip2-base-patch16-256", "--out", str(out)],
        cwd=APP.parent,
        env=isolated,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert "No module named 'app" not in result.stderr
    assert "invalid choice" not in result.stderr
    assert "unrecognized arguments" not in result.stderr


def test_spec_addon_222_the_build_child_still_refuses_an_unknown_part_while_it_accepts_a_siglip_one(tmp_path):
    accepted = subprocess.run(
        [sys.executable, "-m", "app.encoders.build", "--part", "siglip-text", "--model", "llm-jp/waon-siglip2-base-patch16-256", "--out", str(tmp_path / ".tmp-x-1")],
        cwd=APP.parent,
        env={**os.environ, "INTELLIGENCE_DATA_DIR": str(tmp_path / "data"), "HOMEVAULT_DB_PATH": str(tmp_path / "hv.db"), "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "invalid choice" not in accepted.stderr and "unrecognized arguments" not in accepted.stderr
    refused_out = tmp_path / ".tmp-y-1"

    refused = subprocess.run(
        [sys.executable, "-m", "app.encoders.build", "--part", "siglip-audio", "--model", "llm-jp/waon-siglip2-base-patch16-256", "--out", str(refused_out)],
        cwd=APP.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert "No module named 'app" not in refused.stderr
    assert refused.returncode != 0
    assert not refused_out.exists()
