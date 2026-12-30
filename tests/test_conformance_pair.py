import json
import os
import signal
import subprocess
import sys
import time

import pytest

from tracebook.conformance.cli import main


@pytest.fixture
def candidate(tmp_path):
    repo = tmp_path / "engine"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    (repo / "version").write_text("from-pin")
    git("add", "version")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "engine")
    revision = git("rev-parse", "HEAD")
    git("tag", "release")
    (repo / "version").write_text("dirty")
    (repo / "untracked").touch()
    return repo, revision


def adapter_script(path, *, stale=False, diverge=False):
    path.write_text(f"""#!{sys.executable}
import os
from dataclasses import replace
from pathlib import Path
from tracebook.conformance import EngineMetadata, Outcome, ReferenceEngineAdapter, serve_stdio

class Candidate(ReferenceEngineAdapter):
    def __init__(self, config):
        super().__init__(config)
        env = os.environ
        self.metadata = EngineMetadata(
            env["TRACEBOOK_CANDIDATE_NAME"],
            (Path(env["TRACEBOOK_CANDIDATE_DIR"]) / "version").read_text(),
            "Python",
            "stale" if {stale!r} else env["TRACEBOOK_CANDIDATE_REVISION"],
            env["TRACEBOOK_CANDIDATE_SNAPSHOT"],
        )

    def apply(self, event, index):
        observation = super().apply(event, index)
        if {diverge!r}:
            return replace(observation, outcome=Outcome("rejected", "INVALID_ORDER"))
        return observation

raise SystemExit(serve_stdio(Candidate))
""")
    path.chmod(0o755)


def pair_args(candidate, adapter, workspace):
    repo, revision = candidate
    return [
        "qualify-pair",
        str(repo),
        "--candidate-name",
        "example/matcher",
        "--candidate-revision",
        revision,
        "--adapter",
        str(adapter),
        "--workspace",
        str(workspace),
    ]


def test_pair_builds_twice_from_committed_source_and_rejects_stale_packet(
    candidate, tmp_path, monkeypatch, capsys
):
    bundle = tmp_path / "adapter"
    bundle.mkdir()
    adapter_script(bundle / "program")
    build = bundle / "build"
    build.write_text(
        "#!/bin/sh\nset -eu\ntest ! -e built && touch built\n"
        'test ! -e "$TRACEBOOK_CACHE_DIR/stamp" && touch "$TRACEBOOK_CACHE_DIR/stamp"\n'
        'cp -p program "$TRACEBOOK_BUILD_DIR/adapter"\n'
    )
    build.chmod(0o755)
    workspace = tmp_path / "results"
    monkeypatch.setenv("GIT_DIR", str(candidate[0] / ".git"))
    args = pair_args(candidate, bundle, workspace) + ["--tag", "release"]
    assert main(args) == 0
    manifest = json.loads((workspace / "evidence-manifest.json").read_bytes())
    assert manifest["candidate"]["revision"] == candidate[1]
    assert len(manifest["runs"]) == 2
    first, second = manifest["runs"]
    assert first["files"] == second["files"]
    for run in manifest["runs"]:
        assert run["candidate_engine"]["version"] == "from-pin"
        assert not (workspace / run["candidate_root"] / "untracked").exists()
        assert (workspace / run["cache_root"] / "stamp").is_file()
        assert (workspace / run["adapter_root"] / "source" / "built").is_file()
    assert not (bundle / "built").exists()
    assert (candidate[0] / "version").read_text() == "dirty"

    assert (
        main(
            [
                "evidence-verify",
                str(workspace / "evidence-plan.json"),
                "--expected-revision",
                candidate[1].upper(),
                "--output",
                "uppercase.json",
            ]
        )
        == 0
    )
    assert (workspace / "uppercase.json").read_bytes() == (
        workspace / "evidence-manifest.json"
    ).read_bytes()
    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err
    assert (
        main(
            [
                "evidence-verify",
                str(workspace / "evidence-plan.json"),
                "--expected-revision",
                "a" * 40,
                "--output",
                "review.json",
            ]
        )
        == 2
    )
    assert "evidence revision does not match requested revision" in capsys.readouterr().err
    assert not (workspace / "review.json").exists()


@pytest.mark.parametrize(
    "revision, message", [("a" * 40, "Git revision mismatch"), ("HEAD", "full Git commit")]
)
def test_pair_rejects_wrong_pin_before_launch(candidate, tmp_path, revision, message, capsys):
    adapter = tmp_path / "unused"
    adapter_script(adapter)
    workspace = tmp_path / "results"
    assert main(pair_args((candidate[0], revision), adapter, workspace) + ["--tag", "release"]) == 2
    assert message in capsys.readouterr().err
    assert not workspace.exists()


@pytest.mark.parametrize("stale, expected", [(True, 2), (False, 1)])
def test_pair_stops_on_first_failing_run(candidate, tmp_path, stale, expected, capsys):
    adapter = tmp_path / "executable"
    adapter_script(adapter, stale=stale, diverge=not stale)
    workspace = tmp_path / "results"
    assert main(pair_args(candidate, adapter, workspace)) == expected
    report = workspace / "runs/run-1/qualification/qualification.json"
    if stale:
        assert "candidate revision does not match task-pinned identity" in capsys.readouterr().err
        assert not report.exists()
    else:
        assert json.loads(report.read_bytes())["qualified"] is False
    assert not (workspace / "runs/run-2/qualification").exists()
    assert not (workspace / "evidence-manifest.json").exists()


def test_pair_stops_at_failed_build(candidate, tmp_path, capsys):
    adapter = tmp_path / "bundle"
    adapter.mkdir()
    build = adapter / "build"
    build.write_text("#!/bin/sh\nexit 3\n")
    build.chmod(0o755)
    workspace = tmp_path / "results"
    assert main(pair_args(candidate, adapter, workspace)) == 2
    assert "run-1 adapter build failed (exit 3)" in capsys.readouterr().err
    assert not (workspace / "evidence-manifest.json").exists()


@pytest.mark.parametrize("flag, value", [("--timeout", "nan"), ("--build-timeout", "0")])
def test_pair_checks_timeouts_before_creating_workspace(candidate, tmp_path, flag, value, capsys):
    workspace = tmp_path / "results"
    assert main(pair_args(candidate, tmp_path / "unused", workspace) + [flag, value]) == 2
    assert f"{flag} must be a positive finite number" in capsys.readouterr().err
    assert not workspace.exists()


def test_pair_stops_a_hung_build(candidate, tmp_path, capsys):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build = bundle / "build"
    build.write_text("#!/bin/sh\nsleep 20\n")
    build.chmod(0o755)
    workspace = tmp_path / "results"
    assert main(pair_args(candidate, bundle, workspace) + ["--build-timeout", "0.1"]) == 2
    assert "adapter build timed out" in capsys.readouterr().err
    assert not (workspace / "evidence-manifest.json").exists()


@pytest.mark.skipif(os.name != "posix", reason="checks POSIX process-group cancellation")
def test_terminating_cli_stops_active_build(candidate, tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    workspace = tmp_path / "results"
    build = bundle / "build"
    build.write_text(
        '#!/bin/sh\nset -eu\ncd "$TRACEBOOK_BUILD_DIR"\n'
        'echo "$$" > pid.tmp && mv pid.tmp pid\nexec sleep 30\n'
    )
    build.chmod(0o755)
    pid_file = workspace / "runs/run-1/build/pid"
    command = [
        sys.executable,
        "-m",
        "tracebook.conformance.cli",
        *pair_args(candidate, bundle, workspace),
    ]
    with subprocess.Popen(command) as cli:
        try:
            deadline = time.monotonic() + 10
            while not pid_file.is_file() and time.monotonic() < deadline and cli.poll() is None:
                time.sleep(0.02)
            assert pid_file.is_file()
            build_pid = int(pid_file.read_text())
            cli.terminate()
            assert cli.wait(timeout=5) == 128 + signal.SIGTERM
            with pytest.raises(ProcessLookupError):
                os.kill(build_pid, 0)
            assert not (workspace / "evidence-manifest.json").exists()
        finally:
            if cli.poll() is None:
                cli.kill()


@pytest.mark.parametrize("through_parent_alias", [False, True])
def test_pair_rejects_a_workspace_that_git_would_split_before_checkout(
    candidate, tmp_path, monkeypatch, capsys, through_parent_alias
):
    parent = candidate[0] / f"local{os.pathsep}captures"
    if through_parent_alias:
        parent.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        workspace = alias / "results"
    else:
        workspace = parent
    adapter = tmp_path / "adapter"
    adapter_script(adapter)

    def unexpected_checkout(*args, **kwargs):
        pytest.fail("Git checkout started with an ambiguous workspace ceiling")

    monkeypatch.setattr("tracebook.conformance.pair._checkout", unexpected_checkout)
    assert main(pair_args(candidate, adapter, workspace)) == 2
    assert f"path separator {os.pathsep!r}" in capsys.readouterr().err
    assert not workspace.exists()


@pytest.mark.parametrize("replace_with_alias", [True, False])
def test_pair_never_publishes_through_replaced_parent(
    candidate, tmp_path, monkeypatch, capsys, replace_with_alias
):
    from tracebook.conformance import pair

    parent = tmp_path / "reports"
    parent.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    adapter = tmp_path / "adapter"
    adapter_script(adapter)
    prepare = pair.prepare_evidence_workspace

    def redirect(*args, **kwargs):
        parent.rename(tmp_path / "moved")
        if replace_with_alias:
            parent.symlink_to(outside, target_is_directory=True)
        else:
            parent.mkdir()
        (parent / "keep").write_text("independent output")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(pair, "prepare_evidence_workspace", redirect)
    assert main(pair_args(candidate, adapter, parent / "results")) == 2
    assert "workspace changed" in capsys.readouterr().err
    assert (parent / "keep").read_text() == "independent output"
    assert [entry.name for entry in parent.iterdir()] == ["keep"]
    assert not list((tmp_path / "moved").iterdir())


def test_pair_preserves_competing_workspace(candidate, tmp_path, monkeypatch, capsys):
    from tracebook.conformance import pair

    target = tmp_path / "reports" / "results"
    adapter = tmp_path / "adapter"
    adapter_script(adapter)
    prepare = pair.prepare_evidence_workspace

    def compete(*args, **kwargs):
        target.mkdir(parents=True)
        (target / "keep").write_text("competing output")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(pair, "prepare_evidence_workspace", compete)
    assert main(pair_args(candidate, adapter, target)) == 2
    assert "already exists" in capsys.readouterr().err
    assert (target / "keep").read_text() == "competing output"
    assert [entry.name for entry in target.iterdir()] == ["keep"]


def test_pair_cannot_replace_an_empty_workspace_created_during_publication(
    candidate, tmp_path, monkeypatch, capsys
):
    from tracebook.conformance import pair

    target = tmp_path / "reports" / "results"
    adapter = tmp_path / "adapter"
    adapter_script(adapter)
    publish = pair.publish_directory
    competing = []

    def compete(source, destination, parent_fd):
        destination.mkdir()
        competing.append(destination.stat())
        publish(source, destination, parent_fd)

    monkeypatch.setattr(pair, "publish_directory", compete)
    assert main(pair_args(candidate, adapter, target)) == 2
    assert "already exists" in capsys.readouterr().err
    assert os.path.samestat(target.stat(), competing[0])
    assert not list(target.iterdir())


@pytest.mark.parametrize("feature", ["O_DIRECTORY", "O_NOFOLLOW", "supports_dir_fd"])
def test_pair_requires_descriptor_support_before_checkout(
    candidate, tmp_path, monkeypatch, capsys, feature
):
    adapter = tmp_path / "adapter"
    adapter_script(adapter)
    target = tmp_path / "reports" / "results"
    if feature == "supports_dir_fd":
        monkeypatch.setattr(os, feature, set())
    else:
        monkeypatch.delattr(os, feature, raising=False)
    assert main(pair_args(candidate, adapter, target)) == 2
    assert "requires descriptor-relative" in capsys.readouterr().err
    assert not target.parent.exists()


@pytest.mark.parametrize("hook_environment", [False, True])
def test_build_and_launch_do_not_resolve_the_callers_working_tree(
    candidate, tmp_path, monkeypatch, capsys, hook_environment
):
    repo, _ = candidate
    workspace = repo / "results"
    adapter = tmp_path / "bundle"
    adapter.mkdir()
    adapter_script(adapter / "program", stale=True)
    if hook_environment:
        monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(repo))
        monkeypatch.setenv("GIT_INDEX_FILE", str(repo / ".git" / "index"))
        monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
        monkeypatch.setenv("GIT_CONFIG_KEY_0", "example.local")
        monkeypatch.setenv("GIT_CONFIG_VALUE_0", "unrelated")
    monkeypatch.setenv("CAPTURE_TOOLCHAIN", "preserved")
    checks = """#!/bin/sh
set -eu
test -z "${GIT_DIR-}${GIT_WORK_TREE-}${GIT_INDEX_FILE-}"
test -z "${GIT_CONFIG_COUNT-}${GIT_CONFIG_KEY_0-}${GIT_CONFIG_VALUE_0-}"
test "$CAPTURE_TOOLCHAIN" = preserved
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then exit 8; fi
"""
    build = adapter / "build"
    build.write_text(checks + 'cp -p launch "$TRACEBOOK_BUILD_DIR/adapter"\n')
    build.chmod(0o755)
    launch = adapter / "launch"
    launch.write_text(checks + 'touch "$TRACEBOOK_BUILD_DIR/launched"\nexec ./program\n')
    launch.chmod(0o755)

    assert main(pair_args(candidate, adapter, workspace)) == 2
    assert "candidate revision does not match" in capsys.readouterr().err
    assert (workspace / "runs/run-1/build/launched").is_file()
    if hook_environment:
        assert os.environ["GIT_DIR"] == str(repo / ".git")
        assert os.environ["GIT_CONFIG_VALUE_0"] == "unrelated"


def test_pair_stops_before_launch_when_the_builder_changes_the_engine(candidate, tmp_path, capsys):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build = bundle / "build"
    build.write_text(
        '#!/bin/sh\nset -eu\nprintf edited > "$TRACEBOOK_CANDIDATE_DIR/version"\n'
        'cp -p program "$TRACEBOOK_BUILD_DIR/adapter"\n'
    )
    build.chmod(0o755)
    program = bundle / "program"
    program.write_text('#!/bin/sh\ntouch "$TRACEBOOK_BUILD_DIR/launched"\n')
    program.chmod(0o755)
    workspace = tmp_path / "results"

    assert main(pair_args(candidate, bundle, workspace)) == 2
    assert "run-1 candidate tree changed during build" in capsys.readouterr().err
    assert not (workspace / "runs/run-1/build/launched").exists()
    assert not (workspace / "runs/run-2/qualification").exists()
    assert not (workspace / "evidence-manifest.json").exists()


@pytest.mark.parametrize(
    "contaminated",
    ["adapter/source/program", "candidate/version", "build/intermediate", "cache/stamp"],
)
def test_pair_rechecks_the_second_capture_before_building(
    candidate, tmp_path, monkeypatch, capsys, contaminated
):
    from tracebook.conformance import ReferenceEngineAdapter, run_qualification

    workspace = tmp_path / "results"
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build = bundle / "build"
    build.write_text(
        '#!/bin/sh\nset -eu\ntouch "$TRACEBOOK_BUILD_DIR/started"\n'
        'cp -p program "$TRACEBOOK_BUILD_DIR/adapter"\n'
    )
    build.chmod(0o755)
    adapter_script(bundle / "program")

    def first_run(*args, **kwargs):
        (workspace / "runs/run-2" / contaminated).write_text("stale")
        return run_qualification(ReferenceEngineAdapter, seed=42, traces=1, events_per_trace=200)

    monkeypatch.setattr("tracebook.conformance.pair.run_qualification", first_run)
    assert main(pair_args(candidate, bundle, workspace)) == 2
    assert "run-2" in capsys.readouterr().err
    assert (workspace / "runs/run-1/build/started").exists()
    assert not (workspace / "runs/run-2/build/started").exists()
    assert not (workspace / "runs/run-2/qualification").exists()
    assert not (workspace / "evidence-manifest.json").exists()
