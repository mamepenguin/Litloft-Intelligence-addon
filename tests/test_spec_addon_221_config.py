"""SPEC-ADDON-221 I9b: ``models.onnx_encoders`` and how it is read."""

from __future__ import annotations

import logging

import pytest

from app.config import load_settings


def _load(tmp_path, monkeypatch, models_yaml: str):
    config_file = tmp_path / "search-config.yml"
    config_file.write_text(models_yaml)
    monkeypatch.setenv("INTELLIGENCE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HOMEVAULT_DB_PATH", str(tmp_path / "hv.db"))
    monkeypatch.setenv("SEARCH_CONFIG_PATH", str(config_file))
    return load_settings()


def _warned(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "onnx_encoders" in r.getMessage()
    ]


@pytest.mark.parametrize(
    ("yaml_value", "expected"),
    [
        ("true", True),
        ("false", False),
        ('"true"', True),
        ('"false"', False),
    ],
)
def test_spec_addon_221_i9b_a_bool_or_the_strings_true_and_false_are_taken_as_they_are(
    tmp_path, monkeypatch, caplog, yaml_value, expected,
):
    caplog.set_level(logging.WARNING)

    settings = _load(tmp_path, monkeypatch, f"models:\n  onnx_encoders: {yaml_value}\n")

    assert settings.models.onnx_encoders is expected
    assert _warned(caplog) == []


def test_spec_addon_221_i9b_the_setting_is_on_when_it_is_not_written(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)

    settings = _load(tmp_path, monkeypatch, "models:\n  whisper: openai/whisper-large\n")

    assert settings.models.onnx_encoders is True
    assert _warned(caplog) == []


@pytest.mark.parametrize("yaml_value", ['"yes"', '"maybe"', '"0"', "5", '"True"', '"FALSE"', '"False"'])
def test_spec_addon_221_i9b_any_other_value_is_on_with_a_warning(tmp_path, monkeypatch, caplog, yaml_value):
    caplog.set_level(logging.WARNING)

    settings = _load(tmp_path, monkeypatch, f"models:\n  onnx_encoders: {yaml_value}\n")

    assert settings.models.onnx_encoders is True
    assert len(_warned(caplog)) == 1
