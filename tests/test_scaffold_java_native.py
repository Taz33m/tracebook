"""Compile and exercise the generated Java starter with JDK 17 or later."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "src/tracebook/scaffold/java/project"
pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_JAVA") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_JAVA=1 for the optional native build",
)


def java_probe(root, source, *files):
    probe = root / "Probe.java"
    probe.write_text(source, encoding="utf-8")
    subprocess.run(
        ["javac", "--release", "17", "-d", root, *(PROJECT / f for f in files), probe],
        check=True,
        timeout=60,
    )
    assert (root / "Probe.class").read_bytes()[6:8] == b"\x00\x3d"
    subprocess.run(["java", "-cp", root, "Probe"], check=True, timeout=20)


def test_java_hooks_are_standalone_and_cannot_return_fills_on_rejection(tmp_path):
    java_probe(
        tmp_path,
        """
import starter.Engine;
import starter.Book.*;
import java.util.List;
public class Probe {
    public static void main(String[] args) {
        try (Engine engine = new Engine("TEST")) {
            engine.replace(new Change(1, null, 0L), new At(2, null));
            throw new AssertionError("unimplemented replace passed");
        } catch (UnsupportedOperationException expected) {
            if (!expected.getMessage().contains("implement replace")) throw expected;
        }
        try {
            new Reply(List.of(new Fill(1, 2, 3, 4)), Reject.INVALID_ORDER);
            throw new AssertionError("mixed reply accepted");
        } catch (IllegalArgumentException expected) {
            if (!expected.getMessage().contains("trades")) throw expected;
        }
    }
}
""",
        "Book.java",
        "Engine.java",
    )
