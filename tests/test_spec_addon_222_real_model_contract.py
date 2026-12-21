"""What the SigLIP 2 weights require and the fakes cannot check: the text body sees every one of
the 64 positions, and the build child names everything it uses (SPEC-ADDON-222 item 10, I1)."""

from __future__ import annotations

import ast
from pathlib import Path

from tests.onnx_encoder_doubles import world  # noqa: F401
from tests.onnx_siglip_doubles import configure, ready_siglip, sig, text_call  # noqa: F401

BUILD = Path(__file__).resolve().parent.parent / "app" / "encoders" / "build.py"


def test_spec_addon_222_item10_the_text_body_is_fed_the_embeddings_and_no_mask_that_hides_the_padding(sig):  # noqa: F811
    w = sig
    configure(w)
    ready_siglip(w)
    fed_keys: list[set[str]] = []
    real_run = w.ort.InferenceSession.run

    def record(self, output_names, feed, run_options=None):
        fed_keys.append(set(feed))
        return real_run(self, output_names, feed, run_options)

    w.monkeypatch.setattr(w.ort.InferenceSession, "run", record)

    path, _ = text_call(w, "a short query")

    assert path == "onnx"
    assert fed_keys == [{"inputs_embeds"}]


def _bound_names(function: ast.AST) -> set[str]:
    bound: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    return bound


def test_spec_addon_222_i1_every_library_name_the_build_child_uses_is_imported_where_it_is_used():
    tree = ast.parse(BUILD.read_text())
    module_bound = _bound_names(
        ast.Module(body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))], type_ignores=[])
    )
    unbound: list[str] = []
    for function in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        used = {
            node.id
            for node in ast.walk(function)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in {"np", "torch"}
        }
        for name in sorted(used - module_bound - _bound_names(function)):
            unbound.append(f"{function.name}: {name}")
    assert unbound == []
