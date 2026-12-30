"""Build and exercise generated C++ projects when native tooling is installed."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tracebook.scaffold.cpp import render

PROJECT = Path(__file__).resolve().parents[1] / "src/tracebook/scaffold/cpp/project"
pytestmark = pytest.mark.skipif(
    os.environ.get("TRACEBOOK_TEST_SCAFFOLD_CPP") != "1",
    reason="set TRACEBOOK_TEST_SCAFFOLD_CPP=1 to build C++ projects",
)


def test_hooks_are_usable_without_protocol_or_python_headers(tmp_path):
    source = r"""
#include "engine.hpp"
#include <iostream>
#include <type_traits>

using namespace tracebook;
static_assert(!std::is_convertible_v<bool, Reply>);
static_assert(!std::is_convertible_v<int, Side>);
int main() {
    Book book{"ABC"};
    try {
        book.submit({1, Side::Sell, 123, 42, -7}, {1, std::nullopt});
    } catch (const std::logic_error& error) {
        std::cout << error.what();
        return 0;
    }
    return 1;
}
"""
    program = tmp_path / "hooks"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-I",
            PROJECT,
            "-x",
            "c++",
            "-",
            "-o",
            program,
        ],
        input=source,
        text=True,
        check=True,
        timeout=60,
    )
    message = subprocess.check_output([program], text=True, timeout=10)
    assert message == "engine.hpp: implement Book::submit"


def project(root):
    for path, body in render().items():
        (root / path).write_bytes(body)
    return root


def build(root, *options):
    subprocess.run([sys.executable, "build.py", *options], cwd=root, check=True, timeout=180)


@pytest.fixture(scope="module")
def starter(tmp_path_factory):
    root = project(tmp_path_factory.mktemp("cpp with spaces"))
    build(root)
    return root


def test_native_bridge_preserves_width_and_optional_inputs(starter):
    script = """
import _tracebook_cpp as cpp

order = cpp.Limit(2**64 - 1, cpp.Side.BUY, 99, 2**64 - 1, -(2**63))
assert (order.id, order.ticks, order.lots, order.owner) == (2**64 - 1, 99, 2**64 - 1, -(2**63))
book = cpp.Book("ABC")
try:
    book.replace(cpp.Change(order.id, 0, None), cpp.At(1, None))
except RuntimeError as error:
    assert "implement Book::replace" in str(error)
else:
    raise AssertionError("unfinished replacement accepted")
"""
    subprocess.run([sys.executable, "-c", script], cwd=starter, check=True, timeout=10)
