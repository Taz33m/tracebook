"""C++ rendering must work in an ordinary Tracebook install without a compiler."""

from tracebook.scaffold.cpp import render


def test_cpp_render_is_deterministic_and_keeps_build_deps_optional():
    files = render()
    assert files == render()
    assert files["requirements.txt"] == b"pybind11==3.0.1\n"
    assert files[".gitignore"].startswith(b"/_tracebook_cpp*.so")
    assert not any(name.endswith((".so", ".in")) for name in files)
    for path, contents in files.items():
        if path.endswith(".py"):
            compile(contents, path, "exec")
