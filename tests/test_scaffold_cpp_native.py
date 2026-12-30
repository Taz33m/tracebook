"""Build and exercise generated C++ projects when native tooling is installed."""

import os
import subprocess
from pathlib import Path

import pytest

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
