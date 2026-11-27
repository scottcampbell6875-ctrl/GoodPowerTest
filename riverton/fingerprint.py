"""Identity of the data and the decision config.

A saved cross-validation is reused only when this fingerprint still matches.
Windows absolute paths are not part of the fingerprint.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from riverton.config import ENSEMBLE_PROTOCOL, FEATURE_VERSION
from riverton.paths import CONFIG, DATA, ROOT


def package_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(f"features={FEATURE_VERSION};ensemble={ENSEMBLE_PROTOCOL}".encode())
    files = [CONFIG, *sorted(DATA.glob("*.csv"))]
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def relative_to_package(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name
