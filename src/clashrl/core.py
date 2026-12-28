"""The compiled inner loops of the simulator (`_core.c`), or None.

`core` is a small C module with the path search and a few loops over units.
It is compiled with the system's C compiler the first time the simulator is
imported (about a second) and kept in `__pycache__` under a name made of the
source's digest, so a changed source is compiled again. Nothing has to be
installed for it: without a compiler, without Python's headers or with
CLASHRL_PURE=1 in the environment `core` is None and pathing.py and world.py
use their Python versions, which give the same results, slower.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SOURCE = Path(__file__).with_name("_core.c")
# No fused multiply-add and no rewritten pow(): Python does neither.
FLAGS = ["-O2", "-fPIC", "-fwrapv", "-ffp-contract=off", "-fno-builtin-pow", "-fno-fast-math"]


def _compiler() -> str | None:
    if sys.platform == "win32":
        return None
    if sys.platform == "darwin":
        # Without the command line tools /usr/bin/cc is a stub that opens a
        # window asking to install them.
        ask = subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, timeout=10)
        if ask.returncode:
            return None
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _build(target: Path) -> bool:
    """Compile `_core.c` into `target`. Several processes may do this at once:
    each writes a file of its own and moves it into place."""
    cc = _compiler()
    include = sysconfig.get_path("include")
    if cc is None or not (Path(include) / "Python.h").exists():
        return False
    target.parent.mkdir(exist_ok=True)
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    try:
        done = subprocess.run([cc, *FLAGS, *link, f"-I{include}", str(SOURCE), "-o", str(part), "-lm"],
                              capture_output=True, timeout=120)
        if done.returncode:
            return False
        os.replace(part, target)
        for old in target.parent.glob(f"_core-*{sysconfig.get_config_var('EXT_SUFFIX')}"):
            if old != target:
                old.unlink(missing_ok=True)         # of an earlier source
        return True
    finally:
        part.unlink(missing_ok=True)


def load():
    """The compiled module, or None."""
    if os.environ.get("CLASHRL_PURE", "") not in ("", "0"):
        return None
    try:
        digest = hashlib.sha256(SOURCE.read_bytes() + repr(FLAGS).encode()).hexdigest()[:16]
        target = SOURCE.parent / "__pycache__" / f"_core-{digest}{sysconfig.get_config_var('EXT_SUFFIX')}"
        if not target.exists() and not _build(target):
            return None
        loader = importlib.machinery.ExtensionFileLoader("clashrl._core", str(target))
        module = importlib.util.module_from_spec(importlib.util.spec_from_loader("clashrl._core", loader))
        loader.exec_module(module)
        return module
    except (OSError, ImportError, subprocess.SubprocessError):
        return None


core = load()
