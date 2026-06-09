"""Configuration loading and runtime (uplink) patching.

The on-ground source of truth is ``config/default.yaml``. In flight we never
re-upload the whole file; instead the OBC receives a small *patch* (a nested
dict of just the keys that changed) and applies it with :meth:`Config.apply_patch`.
This mirrors SUCHAI-4's reprogrammable / re-configurable flight-software design.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def _deep_update(base: dict, patch: Mapping[str, Any]) -> dict:
    """Recursively merge ``patch`` into ``base`` (in place) and return it."""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


class Config:
    """Thin dotted/key access wrapper around the YAML config dict."""

    def __init__(self, data: dict):
        self._data = data

    # -- construction ----------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        path = Path(path) if path else _DEFAULT_PATH
        with open(path, "r", encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh))

    # -- access ----------------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value via dotted path, e.g. ``cfg.get('orbit.altitude_km')``."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def data(self) -> dict:
        return self._data

    # -- runtime reconfiguration (uplink) -------------------------------------
    def apply_patch(self, patch: Mapping[str, Any]) -> "Config":
        """Apply an uplinked configuration delta in place.

        Example uplink payload (as JSON/dict)::

            {"trigger": {"grey_low": 95, "grey_high": 115},
             "acquisition": {"burst_max_seconds": 2.0}}
        """
        _deep_update(self._data, patch)
        return self

    def copy(self) -> "Config":
        return Config(copy.deepcopy(self._data))
