"""Load the historical QASPER pipeline only when replaying experiments."""

import subprocess
import sys
from functools import cache
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

BASE = "815ccc1996cf794fcaf78b2ec4bed3dd50963599"


@cache
def original():
    """Load the immutable Git tree under a separate package name, without checkout."""
    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / "baseline.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", "-o", str(archive), BASE, "researchx"],
            check=True,
        )
        with ZipFile(archive) as z:
            z.extractall(tmp)
        (Path(tmp) / "researchx").rename(Path(tmp) / "original_researchx")
        sys.path.insert(0, tmp)
        try:
            modules = {
                name: import_module("original_researchx." + name)
                for name in (
                    "library",
                    "neural",
                    "assistant",
                    "verification",
                    "embeddings",
                    "reranking",
                    "retrieval",
                    "chunking",
                )
            }
            return SimpleNamespace(**modules)
        finally:
            sys.path.pop(0)
