"""SPEC-ADDON-229 contract items 1, 5 and 9 and invariant I3: how a helper is started, which
environment it gets (an allowlist), that it is started with ``close_fds`` and in its own
process group. Real subprocesses of ``tests/blip_fake_helper.py``, which reads
``/proc/self/environ`` so that what Python adds to ``os.environ`` itself is not counted."""

from __future__ import annotations

import os
import re
import sys

import pytest

from tests.blip_helper_doubles import (
    env,  # noqa: F401
    make_image,
    manager_class,
    pillow_real,  # noqa: F401
)

# Written out from item 9 of the helper contract, independently of the product.
_EXACT = {
    "PYTHONUNBUFFERED", "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
}
_PREFIXES = (
    "HF_", "HUGGING_FACE_", "HUGGINGFACE_", "TRANSFORMERS_", "TORCH_", "PYTORCH_", "TOKENIZERS_", "OMP_",
    "MKL_", "KMP_", "OPENBLAS_", "MALLOC_", "XDG_",
)

ALLOWED_SAMPLE = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/home/litloft",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TMPDIR": "/var/tmp",
    "TZ": "Asia/Tokyo",
    "SSL_CERT_FILE": "/etc/ssl/cert.pem",
    "SSL_CERT_DIR": "/etc/ssl/certs",
    "REQUESTS_CA_BUNDLE": "/etc/ssl/bundle.pem",
    "CURL_CA_BUNDLE": "/etc/ssl/curl.pem",
    "HF_HOME": "/models/hf",
    "HF_HUB_OFFLINE": "1",
    "HUGGING_FACE_HUB_TOKEN": "hf-token-value",
    "HUGGINGFACE_HUB_CACHE": "/models/hub",
    "TRANSFORMERS_CACHE": "/models/tf",
    "TORCH_HOME": "/models/torch",
    "PYTORCH_ENABLE_MPS_FALLBACK": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OPENBLAS_NUM_THREADS": "2",
    "MALLOC_ARENA_MAX": "2",
    "XDG_CACHE_HOME": "/models/xdg",
    "HTTP_PROXY": "http://proxy.example:3128",
    "HTTPS_PROXY": "http://proxy.example:3129",
    "ALL_PROXY": "socks5://proxy.example:1080",
    "NO_PROXY": "localhost,backend",
    "http_proxy": "http://lower.example:3128",
    "https_proxy": "http://lower.example:3129",
    "all_proxy": "socks5://lower.example:1080",
    "no_proxy": "localhost,lower",
}
FORBIDDEN_SAMPLE = {
    "LLM_API_KEY": "sk-secret-1",
    "LLM_API_KEY_OPENAI": "sk-secret-2",
    "CORE_INTERNAL_SECRET": "core-secret",
    "SEARCH_WEBHOOK_SECRET": "webhook-secret",
    "HOMEVAULT_DB_PATH": "/data/data.db",
    "INTELLIGENCE_DATA_DIR": "/intelligence-data",
    "SEARCH_CONFIG_PATH": "/app/search-config.yml",
    "PYTHONPATH": "/somewhere",
    "AWS_SECRET_ACCESS_KEY": "aws-secret",
    "HFX_NOT_A_PREFIX": "x",
    "OMPX_NOT_A_PREFIX": "x",
    "SSL_CERT_FILEX": "x",
    "hf_lower_case": "x",
    "Http_Proxy": "http://mixed.example",
    "PYTHON_PATH": "x",
}


def _expected_from(server_env: dict[str, str]) -> dict[str, str]:
    expected = {k: v for k, v in server_env.items() if k in _EXACT or k.startswith(_PREFIXES)}
    expected["PYTHONUNBUFFERED"] = "1"
    return expected


def _seed_server_env(monkeypatch, extra=None):
    for name in list(os.environ):
        if name in _EXACT or name.startswith(_PREFIXES):
            monkeypatch.delenv(name)
    for name, value in {**ALLOWED_SAMPLE, **FORBIDDEN_SAMPLE, **(extra or {})}.items():
        monkeypatch.setenv(name, value)


def _first_start(env):  # noqa: F811
    assert env.caption(make_image()) is not None
    (start,) = env.starts()
    return start


def test_spec_addon_229_i3_a_helpers_environment_is_exactly_the_allowlist(env, monkeypatch):  # noqa: F811
    _seed_server_env(monkeypatch)
    expected = _expected_from(dict(os.environ))
    env.start_blip()

    start = _first_start(env)

    assert start["env"] == expected


def test_spec_addon_229_i3_no_secret_and_no_unlisted_name_reaches_the_helper(env, monkeypatch):  # noqa: F811
    _seed_server_env(monkeypatch)
    env.start_blip()

    start = _first_start(env)

    leaked = sorted(set(start["env"]) & set(FORBIDDEN_SAMPLE))
    assert leaked == []
    assert not [n for n in start["env"] if n.startswith("LLM_API_KEY")]
    assert "CORE_INTERNAL_SECRET" not in start["env"]
    assert all("sk-secret" not in v and "core-secret" not in v for v in start["env"].values())


@pytest.mark.parametrize("name", sorted(ALLOWED_SAMPLE))
def test_spec_addon_229_i3_every_listed_name_that_the_server_has_is_passed_with_its_value(env, monkeypatch, name):  # noqa: F811
    _seed_server_env(monkeypatch)
    env.start_blip()

    start = _first_start(env)

    assert start["env"].get(name) == ALLOWED_SAMPLE[name]


def test_spec_addon_229_i3_a_listed_name_the_server_lacks_is_not_invented(env, monkeypatch):  # noqa: F811
    _seed_server_env(monkeypatch)
    for name in ("TZ", "HF_HOME", "http_proxy", "XDG_CACHE_HOME", "SSL_CERT_DIR"):
        monkeypatch.delenv(name)
    env.start_blip()

    start = _first_start(env)

    assert not {"TZ", "HF_HOME", "http_proxy", "XDG_CACHE_HOME", "SSL_CERT_DIR"} & set(start["env"])
    assert start["env"] == _expected_from(dict(os.environ))


@pytest.mark.parametrize("server_value", [None, "0", "", "1"])
def test_spec_addon_229_item8_the_manager_sets_pythonunbuffered_to_one(env, monkeypatch, server_value):  # noqa: F811
    _seed_server_env(monkeypatch)
    if server_value is None:
        monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    else:
        monkeypatch.setenv("PYTHONUNBUFFERED", server_value)
    env.start_blip()

    start = _first_start(env)

    assert start["env"]["PYTHONUNBUFFERED"] == "1"


def test_spec_addon_229_i3_the_helper_is_started_in_its_own_process_group(env):  # noqa: F811
    env.start_blip()

    start = _first_start(env)

    assert start["pgid"] == start["pid"], "the helper leads its own group"
    assert start["pgid"] != os.getpgid(0), "and not the server's"
    assert start["ppid"] == os.getpid()


def test_spec_addon_229_i3_the_helper_is_started_with_close_fds(env):  # noqa: F811
    read_end, write_end = os.pipe()
    os.set_inheritable(write_end, True)
    os.set_inheritable(read_end, True)
    try:
        env.start_blip(command=env.command(leak_fd=write_end))

        start = _first_start(env)
    finally:
        os.close(read_end)
        os.close(write_end)

    assert start["leak_fd_open"] is False
    assert write_end not in start["open_fds"] and read_end not in start["open_fds"]


def test_spec_addon_229_i3_close_fds_and_a_new_group_are_requested_of_the_process_start(env):  # noqa: F811
    env.record_popen(fail=True)
    env.start_blip()

    assert env.caption(make_image()) is None

    (args, kwargs), *_ = env.popen_calls
    assert kwargs.get("close_fds", True) is True
    assert (
        kwargs.get("start_new_session") is True
        or kwargs.get("process_group") is not None
        or kwargs.get("preexec_fn") is not None
    ), "the child is not started in its own session or group"
    assert kwargs.get("shell", False) is False
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    assert set(kwargs["env"]) <= _EXACT | {n for n in kwargs["env"] if n.startswith(_PREFIXES)}


def test_spec_addon_229_item1_the_helper_runs_in_the_servers_working_directory(env, tmp_path, monkeypatch):  # noqa: F811
    elsewhere = tmp_path / "server-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    env.start_blip()

    start = _first_start(env)

    assert os.path.realpath(start["cwd"]) == os.path.realpath(elsewhere)


def test_spec_addon_229_item1_the_default_command_is_the_documented_one(env):  # noqa: F811
    env.settings(model="org/blip-test-model")
    env.record_popen(fail=True)
    env.use_default_manager()

    assert env.caption(make_image()) is None

    (args, kwargs), *_ = env.popen_calls
    command = args[0] if args else kwargs["args"]
    assert list(command) == [
        sys.executable,
        "-m",
        "app.helpers.blip",
        "--model",
        "org/blip-test-model",
        "--cache-dir",
        str(env.cache),
        "--backend",
        "app.helpers.blip_model",
    ]


def test_spec_addon_229_item1_a_manager_takes_its_command_as_an_argument(env):  # noqa: F811
    marker = "/nonexistent/some-other-interpreter"
    env.record_popen(fail=True)
    manager = manager_class()(command=[marker, "-m", "x"])
    env.managers.append(manager)
    env.install(manager)

    env.caption(make_image())

    (args, kwargs), *_ = env.popen_calls
    command = args[0] if args else kwargs["args"]
    assert list(command) == [marker, "-m", "x"]
    assert re.search(r"nonexistent", " ".join(map(str, command)))
