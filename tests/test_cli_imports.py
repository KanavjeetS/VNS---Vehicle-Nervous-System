"""Basic serving/verification commands must not load the CNN training runtime."""

from __future__ import annotations

import subprocess
import sys


def test_verify_in_clean_process_does_not_import_jax() -> None:
    script = """
import sys
from vns.cli import main
from tempfile import TemporaryDirectory
with TemporaryDirectory() as tmp:
    assert main(["verify", "--data-dir", tmp]) == 1
assert "jax" not in sys.modules
assert "vns.models.cnn" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - fixed script and current interpreter only
