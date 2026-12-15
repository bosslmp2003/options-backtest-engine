"""What a run needs to be reproduced: the code, the settings and the versions.

The manifest holds no clock time, machine name or path, so two runs of the same
code with the same settings write the same manifest. A run folder is never
overwritten.
"""
import hashlib
import platform
from pathlib import Path

import numpy
import pandas
import scipy


def source_signature(package_dir=None) -> dict[str, str]:
    """SHA-256 of every source file of the package, by relative name."""
    root = Path(package_dir) if package_dir else Path(__file__).resolve().parent
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in sorted(root.rglob("*.py"))}


def build_manifest(settings: dict) -> dict:
    files = source_signature()
    combined = hashlib.sha256("".join(f"{name}:{digest}\n" for name, digest in files.items()).encode()).hexdigest()
    return {
        "code_sha256": combined, "files": files, "settings": settings,
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "pandas": pandas.__version__, "scipy": scipy.__version__},
    }


def new_run_dir(root, name: str) -> Path:
    path = Path(root) / name
    path.mkdir(parents=True, exist_ok=False)   # raises rather than overwrite an earlier run
    return path
