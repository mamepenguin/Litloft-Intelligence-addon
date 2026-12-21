"""SPEC-ADDON-231 I10: the route is declared in the addon's manifest, so the core proxy
gates it before a request reaches the addon.

The proxy lives in core; what the addon owns, and a test here can pin, is the declaration:
a missing field is behaviour (a locked drive must answer 403 and a policy-off drive 404).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTE = "/suggested-tag-index/dismiss-tag"


def _entries(method: str, path: str) -> list[dict]:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    return [
        r for r in manifest["proxy"]["routes"]
        if r["path"] == path and method in r["methods"]
    ]


def test_spec_addon_231_i10_the_route_is_declared_once_for_post():
    """SPEC-ADDON-231 I10."""
    assert len(_entries("POST", ROUTE)) == 1


def test_spec_addon_231_i10_the_route_requires_a_drive_and_the_auto_tags_feature():
    """SPEC-ADDON-231 I10 and item 6: ``pre_check`` ``addon_feature`` ``auto_tags`` with
    ``require_drive``, as the other ``/suggested-tag-index`` routes."""
    entry = _entries("POST", ROUTE)[0]

    assert entry["pre_check"] == {"type": "addon_feature", "feature": "auto_tags"}
    assert entry["require_drive"] is True
    assert not entry.get("drive_optional")


def test_spec_addon_231_touch_points_the_route_declares_a_thirty_second_timeout():
    """SPEC-ADDON-231 Touch points: ``timeout`` 30 as the list routes have."""
    assert _entries("POST", ROUTE)[0]["timeout"] == 30


def test_spec_addon_231_i10_the_route_is_declared_like_its_siblings():
    """SPEC-ADDON-231 I10: the same gate as every other ``/suggested-tag-index`` route."""
    siblings = [
        _entries(method, path)[0]
        for method, path in (
            ("GET", "/suggested-tag-index/tags"),
            ("GET", "/suggested-tag-index/files"),
            ("POST", "/suggested-tag-index/dismiss"),
        )
    ]
    entry = _entries("POST", ROUTE)[0]

    assert len(_entries("POST", ROUTE)) == 1
    for sibling in siblings:
        assert entry["pre_check"] == sibling["pre_check"]
        assert entry["require_drive"] == sibling["require_drive"]
