"""SPEC-ADDON-233: the Whisper import goes through ``ml_imports.import_faster_whisper``, which
refuses ``torch`` and ``transformers`` to that import, on that thread, and to nothing else.

SPEC-ID: SPEC-ADDON-233

The loader's lines (I1 to I3) run in a fresh interpreter with a fake ``torch``, ``transformers``,
``ctranslate2`` and ``faster_whisper`` on ``sys.path`` (``tests/fixtures/fake_ml_libs``; the fake
``ctranslate2`` does ``try: import torch`` as the real one does), because the suite's
``conftest.py`` puts stubs for those names into ``sys.modules`` and a name already there is
returned as it is.

R-5 only, and not testable here: I1's ``libtorch`` is not mapped in PID 1 after a transcription,
and I3's transcription text, segment times and word times with and without the loader are equal
(they need the real libraries, a real video and a server); see the two skipped tests.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

ADDON = Path(__file__).resolve().parents[1]
APP = ADDON / "app"
FAKE_LIBS = Path(__file__).resolve().parent / "fixtures" / "fake_ml_libs"

PRELUDE = f"""
import builtins, json, sys, threading, time
sys.path.insert(0, {str(ADDON)!r})
sys.path.insert(0, LIBS)
"""


def _run(script: str, *, libs: Path = FAKE_LIBS, env: dict | None = None) -> dict:
    """Run ``script`` in a fresh interpreter; its last stdout line is a JSON object."""
    code = PRELUDE.replace("LIBS", repr(str(libs))) + textwrap.dedent(script)
    child_env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", **(env or {})}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ADDON,
        env=child_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _control_plain_import_brings_torch() -> None:
    """The fake libraries behave as the real ones: a plain import loads torch and transformers."""
    out = _run(
        """
        import faster_whisper
        print(json.dumps({"torch": "torch" in sys.modules, "transformers": "transformers" in sys.modules}))
        """
    )
    assert out == {"torch": True, "transformers": True}, "the fakes do not model the real import"


# --- I1 ---------------------------------------------------------------------------------------


def test_spec_addon_233_I1_after_the_loader_imports_faster_whisper_neither_torch_nor_transformers_is_loaded():
    _control_plain_import_brings_torch()

    out = _run(
        """
        from app.workers import ml_imports
        module = ml_imports.import_faster_whisper()
        print(json.dumps({
            "name": module.__name__,
            "has_model": hasattr(module, "WhisperModel") and hasattr(module, "BatchedInferencePipeline"),
            "torch": "torch" in sys.modules,
            "transformers": "transformers" in sys.modules,
            "torch_children": sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "transformers")),
            "ct_torch": sys.modules["ctranslate2"].torch_is_available,
            "ct_transformers": sys.modules["ctranslate2"].transformers_is_available,
        }))
        """
    )

    assert out["name"] == "faster_whisper"
    assert out["has_model"], "the caller takes its names from the returned module"
    assert out["torch_children"] == []
    assert out["ct_torch"] is False and out["ct_transformers"] is False, (
        "ctranslate2 must see the packages as not installed"
    )


def test_spec_addon_233_I1_a_submodule_import_returns_that_submodule_and_loads_neither():
    out = _run(
        """
        from app.workers import ml_imports
        vad = ml_imports.import_faster_whisper("vad")
        print(json.dumps({
            "name": vad.__name__,
            "has": callable(getattr(vad, "get_speech_timestamps", None)),
            "torch_children": sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "transformers")),
        }))
        """
    )

    assert out["name"] == "faster_whisper.vad"
    assert out["has"]
    assert out["torch_children"] == []


# --- I2 ---------------------------------------------------------------------------------------

REFUSED = [
    "import_torch",
    "import_torch_nn",
    "from_torch_import_nn",
    "import_module_torch",
    "dunder_import_torch",
    "import_transformers",
    "import_transformers_models",
    "import_module_transformers",
]


@pytest.fixture(scope="module")
def probed_while_marked():
    _control_plain_import_brings_torch()
    return _run(
        """
        from app.workers import ml_imports
        ml_imports.import_faster_whisper()
        print(json.dumps({
            "probe": builtins._fake_probe,
            "torch": "torch" in sys.modules,
            "transformers": "transformers" in sys.modules,
        }))
        """
    )


@pytest.mark.parametrize("form", REFUSED)
def test_spec_addon_233_I2_every_form_of_an_import_of_torch_or_transformers_by_the_marked_thread_is_refused_as_not_installed(
    probed_while_marked, form
):
    error_type, name = probed_while_marked["probe"][form]

    assert error_type == "ModuleNotFoundError"
    assert name.split(".")[0] in ("torch", "transformers")


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("stdlib", None),
        ("torchvision", None),
        ("missing", ["ModuleNotFoundError", "fake_missing_pkg_xyz"]),
    ],
)
def test_spec_addon_233_I2_an_import_of_anything_else_by_the_marked_thread_is_untouched(
    probed_while_marked, form, expected
):
    assert probed_while_marked["probe"][form] == expected


def test_spec_addon_233_I2_the_refusal_leaves_nothing_in_sys_modules(probed_while_marked):
    assert probed_while_marked["torch"] is False
    assert probed_while_marked["transformers"] is False


def test_spec_addon_233_I2_another_thread_importing_torch_while_the_loader_is_inside_gets_the_real_module():
    _control_plain_import_brings_torch()

    out = _run(
        """
        from app.workers import ml_imports
        gate = {"inside": threading.Event(), "go": threading.Event()}
        builtins._fake_gate = gate
        result = {}

        def loader():
            try:
                module = ml_imports.import_faster_whisper()
                result["name"] = module.__name__
            except BaseException as exc:
                result["error"] = repr(exc)

        thread = threading.Thread(target=loader)
        thread.start()
        assert gate["inside"].wait(30), "the loader never got inside the import"
        import torch
        import transformers
        result["other_thread_torch_is_fake"] = getattr(torch, "__fake__", False)
        result["other_thread_transformers_is_fake"] = getattr(transformers, "__fake__", False)
        before = (sys.modules["torch"], sys.modules["transformers"])
        gate["go"].set()
        thread.join(30)
        result["finished"] = not thread.is_alive()
        result["torch_kept"] = sys.modules.get("torch") is before[0]
        result["transformers_kept"] = sys.modules.get("transformers") is before[1]
        result["ct_torch"] = sys.modules["ctranslate2"].torch_is_available
        print(json.dumps(result))
        """
    )

    assert out.get("error") is None and out["name"] == "faster_whisper"
    assert out["other_thread_torch_is_fake"] is True
    assert out["other_thread_transformers_is_fake"] is True
    assert out["finished"] is True
    assert out["torch_kept"] and out["transformers_kept"], "a module is never removed or replaced"
    assert out["ct_torch"] is False, "the loader's own thread was refused before the other thread imported"


def test_spec_addon_233_I2_a_thread_that_goes_through_import_ml_libraries_never_waits_for_the_whisper_import():
    _control_plain_import_brings_torch()

    out = _run(
        """
        from app.workers import ml_imports
        gate = {"inside": threading.Event(), "go": threading.Event()}
        builtins._fake_gate = gate
        thread = threading.Thread(target=ml_imports.import_faster_whisper)
        thread.start()
        assert gate["inside"].wait(30)
        started = time.monotonic()
        ml_imports.import_ml_libraries()
        waited = time.monotonic() - started
        gate["go"].set()
        thread.join(30)
        print(json.dumps({"waited": waited, "transformers": getattr(sys.modules.get("transformers"), "__fake__", False)}))
        """
    )

    assert out["waited"] < 5.0, "import_ml_libraries waited for the faster_whisper import"
    assert out["transformers"] is True


def test_spec_addon_233_I2_the_loader_takes_no_lock_in_particular_not_the_one_import_ml_libraries_holds():
    from app.workers import ml_imports

    done = threading.Event()
    seen = {}

    def call():
        seen["module"] = ml_imports.import_faster_whisper()
        done.set()

    with ml_imports._lock:
        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        finished = done.wait(5)

    assert finished, "the loader waited for the lock import_ml_libraries holds"
    assert seen["module"] is not None


def test_spec_addon_233_I2_a_name_already_in_sys_modules_is_returned_as_it_is_and_never_replaced():
    _control_plain_import_brings_torch()

    out = _run(
        """
        import torch
        import torch.nn
        from app.workers import ml_imports
        before = {n: sys.modules[n] for n in ("torch", "torch.nn")}
        module = ml_imports.import_faster_whisper()
        after = {n: sys.modules.get(n) for n in before}
        print(json.dumps({
            "name": module.__name__,
            "same": all(after[n] is before[n] for n in before),
            "ct_torch": sys.modules["ctranslate2"].torch_is_available,
            "probe": builtins._fake_probe,
            "transformers": "transformers" in sys.modules,
        }))
        """
    )

    assert out["same"] is True
    assert out["ct_torch"] is True, "ctranslate2 sees the real torch when it is already there"
    probe = out["probe"]
    assert probe["import_torch"] is None
    assert probe["import_torch_nn"] is None, "a submodule of a package already in sys.modules is not refused"
    assert probe["from_torch_import_nn"] is None
    assert probe["import_module_torch"] is None
    assert probe["import_transformers"][0] == "ModuleNotFoundError", "transformers was not there, so it is refused"
    assert out["transformers"] is False


def test_spec_addon_233_I2_the_mark_is_cleared_when_the_import_raises_and_the_error_reaches_the_caller_unchanged():
    _control_plain_import_brings_torch()

    out = _run(
        """
        from app.workers import ml_imports
        try:
            ml_imports.import_faster_whisper()
            raised = None
        except BaseException as exc:
            raised = [type(exc).__name__, str(exc)]
        import torch
        import transformers
        print(json.dumps({"raised": raised, "torch": getattr(torch, "__fake__", False),
                          "transformers": getattr(transformers, "__fake__", False)}))
        """,
        env={"FAKE_FW_FAIL": "1"},
    )

    assert out["raised"] == ["RuntimeError", "faster_whisper fake failure"]
    assert out["torch"] is True and out["transformers"] is True, "the thread was still refused after the failure"


def test_spec_addon_233_I2_a_faster_whisper_that_is_not_installed_reaches_the_caller_as_the_import_error_and_clears_the_mark(
    tmp_path,
):
    libs = tmp_path / "libs"
    shutil.copytree(FAKE_LIBS, libs, ignore=shutil.ignore_patterns("faster_whisper", "__pycache__"))

    out = _run(
        """
        from app.workers import ml_imports
        try:
            ml_imports.import_faster_whisper()
            raised = None
        except BaseException as exc:
            raised = [type(exc).__name__, getattr(exc, "name", None)]
        import torch
        print(json.dumps({"raised": raised, "torch": getattr(torch, "__fake__", False)}))
        """,
        libs=libs,
    )

    assert out["raised"] == ["ModuleNotFoundError", "faster_whisper"]
    assert out["torch"] is True


# --- I3 ---------------------------------------------------------------------------------------

_FORBIDDEN_ROOTS = {"faster_whisper", "ctranslate2"}
_LOADER_FILE = APP / "workers" / "ml_imports.py"


def _names_a_forbidden_module(node: ast.AST) -> list[str]:
    """Modules of ``faster_whisper`` or ``ctranslate2`` a node imports, whatever its nesting."""
    found = []
    if isinstance(node, ast.Import):
        found += [a.name for a in node.names if a.name.split(".")[0] in _FORBIDDEN_ROOTS]
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0 and (node.module or "").split(".")[0] in _FORBIDDEN_ROOTS:
            found.append(node.module)
    elif isinstance(node, ast.Call):
        func = node.func
        callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if callee in {"import_module", "__import__"} and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.split(".")[0] in _FORBIDDEN_ROOTS:
                    found.append(arg.value)
    return found


def _offenders() -> list[tuple[str, str]]:
    out = []
    for path in sorted(APP.rglob("*.py")):
        if path == _LOADER_FILE:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            out += [(str(path.relative_to(ADDON)), name) for name in _names_a_forbidden_module(node)]
    return out


def test_spec_addon_233_I3_no_module_under_app_other_than_ml_imports_imports_faster_whisper_or_ctranslate2():
    # the detector itself finds a nested import, a from-import, import_module and __import__ calls
    source = textwrap.dedent(
        """
        def f():
            def g():
                import faster_whisper.vad
            from ctranslate2 import models
            importlib.import_module("faster_whisper")
            __import__("ctranslate2.specs")
            importlib.import_module("json")
        """
    )
    found = [n for node in ast.walk(ast.parse(source)) for n in _names_a_forbidden_module(node)]
    assert sorted(found) == ["ctranslate2", "ctranslate2.specs", "faster_whisper", "faster_whisper.vad"]
    assert _LOADER_FILE.is_file()
    assert hasattr(__import__("app.workers.ml_imports", fromlist=["x"]), "import_faster_whisper"), (
        "the one loader the other modules go through"
    )

    assert _offenders() == []


def _calls_to(path: Path, name: str) -> int:
    count = 0
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call):
            func = node.func
            callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            count += callee == name
    return count


def test_spec_addon_233_item1_the_three_server_imports_go_through_the_loader():
    assert _calls_to(APP / "workers" / "whisper.py", "import_faster_whisper") >= 2, (
        "whisper._ensure_loaded and whisper._speech_seconds"
    )
    assert _calls_to(APP / "workers" / "transcription" / "haas_local.py", "import_faster_whisper") >= 1, (
        "haas_local's VAD"
    )


@pytest.mark.skip(reason="R-5 only: needs the real libraries and a server; libtorch mapped in PID 1 after a transcription (I1)")
def test_spec_addon_233_I1_r5_libtorch_is_not_mapped_in_pid_1_after_a_transcription():
    raise AssertionError("measured in R-5")


@pytest.mark.skip(reason="R-5 only: needs the real libraries and a real video; same text, segment times and word times (I3)")
def test_spec_addon_233_I3_r5_the_transcription_is_the_same_with_and_without_the_loader():
    raise AssertionError("measured in R-5")
