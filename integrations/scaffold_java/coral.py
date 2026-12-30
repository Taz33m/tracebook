"""Check the three reviewed Java source trees used for the CoralME trial."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
from dataclasses import dataclass
from pathlib import Path


from tracebook.conformance.evidence import candidate_snapshot_id


@dataclass(frozen=True)
class Pin:
    folder: str
    revision: str
    snapshot: str

    def verify(self, root: Path) -> Path:
        git = shutil.which("git")
        if not git:
            raise ValueError("the local CoralME trial requires Git")
        checkout = root / self.folder
        actual = subprocess.check_output(  # nosec B603
            [git, "--no-replace-objects", "rev-parse", "--verify", "HEAD"],
            cwd=checkout,
            timeout=15,
            text=True,
        )
        if actual.strip() != self.revision:
            raise ValueError(f"{self.folder} requires commit {self.revision}")
        source = checkout / "src/main/java"
        if candidate_snapshot_id(source) != self.snapshot:
            raise ValueError(f"{self.folder} Java sources differ from the reviewed snapshot")
        return source.resolve()


ENGINE = Pin(
    "coralme",
    "7365f478c49712dbce24eeecbaef4f196d78f38d",
    "sha256:318a53e63714a6e64fa943482a98b2adc440d69436f3495f0857eefdd900c00b",
)
COLLECTIONS = Pin(
    "coralds",
    "f9ad58873377bf6f1d9f5209a84063c507e385de",
    "sha256:616e0dd08f14c5e6faef63ff8778caec63a22261e6739b08d05924307b5ba7d8",
)
POOL = Pin(
    "coralpool",
    "da1b89384a0f1f2f397536b656b1897d709c37df",
    "sha256:b2e7cbc9d05ae5a31be46f57b79b6c25f414a0b2669f07e07be31a7ce49732cc",
)
PINS = (ENGINE, COLLECTIONS, POOL)
