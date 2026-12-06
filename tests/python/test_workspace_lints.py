# SPDX-License-Identifier: MIT OR Apache-2.0
"""The root workspace denies cargo's unused-dependency lints (#886, #896)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = (ROOT / "Cargo.toml").read_text()


def test_root_workspace_denies_unused_dependencies_and_workspace_dependencies():
    m = re.search(r"^\[workspace\.lints\.cargo\]\n(.*?)(?=^\[|\Z)", MANIFEST, re.M | re.S)
    assert m, MANIFEST
    table = m.group(1)
    assert re.search(r'^unused_dependencies = "deny"$', table, re.M), table
    assert re.search(r'^unused_workspace_dependencies = "deny"$', table, re.M), table
