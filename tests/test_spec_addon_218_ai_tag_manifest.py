"""SPEC-ADDON-218 and SPEC-ADDON-219 item 6: the three routes the manifest declares.

The core proxy gates on these fields before a request reaches the addon, so a missing
field is behaviour: a locked drive must answer 403 and a policy-off drive 404.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READS = [("GET", "/suggested-tag-index/tags"), ("GET", "/suggested-tag-index/files")]
ROUTES = READS + [("POST", "/suggested-tag-index/dismiss")]


def _routes() -> list[dict]:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    return manifest["proxy"]["routes"]


def _entry(method: str, path: str) -> dict:
    found = [r for r in _routes() if r["path"] == path and method in r["methods"]]
    assert len(found) == 1, f"{method} {path} is declared {len(found)} times"
    return found[0]


@pytest.mark.parametrize("method,path", ROUTES)
def test_each_route_requires_a_drive_and_the_auto_tags_feature(method, path):
    """SPEC-ADDON-218 section 6 and I13."""
    entry = _entry(method, path)

    pre_check = entry["pre_check"]
    assert pre_check["type"] == "addon_feature"
    assert "auto_tags" in pre_check.values()
    assert not entry.get("drive_optional")


@pytest.mark.parametrize("method,path", READS)
def test_the_read_routes_declare_a_thirty_second_timeout(method, path):
    """SPEC-ADDON-218 section 6."""
    assert _entry(method, path)["timeout"] == 30
