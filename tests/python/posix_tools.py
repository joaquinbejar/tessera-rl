# SPDX-License-Identifier: MIT OR Apache-2.0
"""Skip markers for tests that need POSIX tools (#801).

On the Windows wheel runner, `subprocess.run(["bash", ...])` starts
System32's bash.exe, the WSL launcher, even when Git's bash comes first on
PATH: Windows looks in System32 before PATH. With no WSL distribution
installed it prints a UTF-16 notice and exits 1. So the check runs bash the
way the tests do, instead of asking `shutil.which`.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess

import pytest


@functools.cache
def usable_bash() -> bool:
    """Whether `bash` as a subprocess runs a POSIX script."""
    try:
        run = subprocess.run(["bash", "-c", "echo ok"], capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return run.returncode == 0 and run.stdout == b"ok\n"


posix_bash = pytest.mark.skipif(not usable_bash(), reason="needs a POSIX bash (not the WSL launcher)")

# A fake tool written as a `#!/bin/sh` file on PATH: Windows does not run it.
shebang_fakes = pytest.mark.skipif(os.name == "nt", reason="needs #!/bin/sh fakes on PATH (POSIX only)")

sha256_tool = pytest.mark.skipif(
    shutil.which("shasum") is None and shutil.which("sha256sum") is None, reason="needs shasum or sha256sum"
)
