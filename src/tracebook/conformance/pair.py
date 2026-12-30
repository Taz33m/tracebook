"""Build and qualify two independent captures of an explicitly pinned Git commit."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess  # nosec B404
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from ._publish import publication_parent, publish_directory
from .evidence import (
    GIT_COMMIT_HASH,
    _copy_candidate,
    _inside,
    candidate_snapshot_id,
    load_evidence_plan,
    prepare_evidence_workspace,
    write_evidence_manifest,
)
from .exit_codes import exit_code_for_artifact
from .external import ExternalProcessAdapterFactory, _validate_timeout
from .model import ConformanceError, PinnedCandidateIdentity
from .qualification import _QualificationOutputReservation, run_qualification


def _capture_environment() -> dict[str, str]:
    """Remove calling repository state from Git, builds and runtime adapters."""
    try:
        local_vars = subprocess.check_output(  # nosec B603 B607
            ["git", "rev-parse", "--local-env-vars"], text=True
        ).splitlines()
    except subprocess.CalledProcessError as exc:
        raise ConformanceError("could not determine Git repository environment") from exc
    # Git lists GIT_CONFIG_COUNT, but its indexed entries also belong to the caller.
    return {
        key: value
        for key, value in os.environ.items()
        if key not in local_vars and not re.fullmatch(r"GIT_CONFIG_(KEY|VALUE)_[0-9]+", key)
    }


def _checkout(
    repository: str, revision: str, tag: str | None, target: Path, environment: dict[str, str]
) -> None:
    """Fetch the pin into a fresh repository, independent of local working-tree edits."""
    local = Path(repository).expanduser()
    source = str(local.resolve()) if local.is_dir() else repository

    def git(*args: str) -> str:
        return subprocess.run(  # nosec B603 B607
            ["git", "-C", str(target), *args],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
        ).stdout.strip()

    target.mkdir()
    try:
        git("init", "--quiet", *(["--object-format=sha256"] if len(revision) == 64 else []))
        git("remote", "add", "--", "origin", source)
        ref = revision
        if tag is not None:
            ref = f"refs/tags/{tag}"
            git("check-ref-format", ref)
        git("fetch", "--quiet", "--depth=1", "--no-tags", "origin", ref)
        observed = git("rev-parse", "--verify", "FETCH_HEAD^{commit}")
        if observed != revision:
            raise ConformanceError(
                f"Git revision mismatch: expected {revision}, fetched {observed}"
            )
        git("checkout", "--quiet", "--detach", revision)
        if (target / ".gitmodules").is_file():
            git("submodule", "update", "--init", "--recursive")
    except subprocess.CalledProcessError as exc:
        raise ConformanceError(
            f"could not capture Git revision {revision} (exit {exc.returncode})"
        ) from exc


def _require_executable(path: Path) -> None:
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ConformanceError(f"adapter requires an executable file at {path}")


def _build_adapter(
    directory: Path, environment: dict[str, str], timeout: float, run_id: str
) -> None:
    # A detached build needs a supervisor to relay cancellation to its descendants.
    supervise_group = (
        os.name == "posix"
        and threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )

    def terminate(signum: int, _frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    with ExitStack() as cleanup:
        if supervise_group:
            previous = signal.signal(signal.SIGTERM, terminate)
            cleanup.callback(signal.signal, signal.SIGTERM, previous)
        process = cleanup.enter_context(
            subprocess.Popen(  # nosec B603
                [str(directory / "build")],
                cwd=directory,
                env=environment,
                start_new_session=supervise_group,
            )
        )
        try:
            status = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ConformanceError(f"{run_id} adapter build timed out after {timeout:g}s") from exc
        finally:
            if process.returncode is None:
                if supervise_group:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
    if status:
        raise ConformanceError(f"{run_id} adapter build failed (exit {status})")


def _check_clean_capture(
    root: Path, run: dict[str, str], candidate_digest: str, adapter_digest: str
) -> None:
    """Recheck the staged inputs immediately before this run gets control."""
    run_id = run["run_id"]
    for key in ("build_root", "cache_root"):
        directory = _inside(root, root / run[key], f"{run_id} {key}")
        if not directory.is_dir() or any(directory.iterdir()):
            raise ConformanceError(f"{run_id} {key} must start as an empty directory")
    candidate = _inside(root, root / run["candidate_root"], f"{run_id} candidate")
    if candidate_snapshot_id(candidate) != candidate_digest:
        raise ConformanceError(f"{run_id} candidate tree changed before qualification")
    adapter = _inside(root, root / run["adapter_root"], f"{run_id} adapter")
    source = adapter / "source"
    if list(adapter.iterdir()) != [source] or candidate_snapshot_id(source) != adapter_digest:
        raise ConformanceError(f"{run_id} adapter source changed before qualification")


def _check_workspace_parent(workspace: Path, parent_fd: int) -> None:
    parent = workspace.parent
    if (
        parent.resolve() != parent
        or not parent.is_dir()
        or not os.path.samestat(parent.stat(), os.fstat(parent_fd))
    ):
        raise ConformanceError("evidence workspace changed during capture")
    if workspace.exists() or workspace.is_symlink():
        raise ConformanceError(f"evidence workspace already exists: {workspace}")


def qualify_pair(
    repository: str,
    adapter: Path,
    workspace: Path,
    *,
    candidate_name: str,
    revision: str,
    tag: str | None = None,
    timeout: float = 10.0,
    build_timeout: float = 300.0,
) -> tuple[Path, int]:
    """Return the verified manifest, or the failing run's qualification and exit code."""
    _validate_timeout(timeout, "--timeout")
    _validate_timeout(build_timeout, "--build-timeout")
    if not GIT_COMMIT_HASH.fullmatch(revision):
        raise ConformanceError("--candidate-revision requires a full Git commit hash")
    revision = revision.lower()
    workspace = workspace.expanduser().absolute()
    if workspace.exists() or workspace.is_symlink():
        raise ConformanceError(f"evidence workspace already exists: {workspace}")
    workspace = workspace.resolve()
    # Git has no escaping for separators inside GIT_CEILING_DIRECTORIES.
    if os.pathsep in str(workspace):
        raise ConformanceError(
            f"resolved evidence workspace must not contain the Git path separator {os.pathsep!r}"
        )
    adapter = adapter.expanduser().resolve(strict=True)
    if adapter.is_dir() and adapter in workspace.parents:
        raise ConformanceError("evidence workspace must be outside the adapter directory")
    with ExitStack() as stack:
        # Anchor publication before checkout. Avoid exposing either candidate
        # copy at the destination until the plan and both adapters are ready.
        parent_fd = stack.enter_context(publication_parent(workspace.parent))
        _check_workspace_parent(workspace, parent_fd)
        staging = Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="tracebook-pair-"))
        ).resolve()
        capture = staging / "capture"
        if adapter.is_file():
            _require_executable(adapter)
            bundle = staging / "single-adapter"
            bundle.mkdir()
            shutil.copy2(adapter, bundle / "launch")
        else:
            bundle = adapter
        builder = (bundle / "build").is_file()
        _require_executable(bundle / ("build" if builder else "launch"))
        adapter_digest = candidate_snapshot_id(bundle)
        source = staging / "source"
        capture_env = _capture_environment()
        _checkout(repository, revision, tag, source, capture_env)
        plan_path = prepare_evidence_workspace(
            source,
            capture,
            candidate_name=candidate_name,
            candidate_revision=revision,
        )
        plan_path, plan = load_evidence_plan(plan_path)
        if plan_path.parent != capture:
            raise ConformanceError("evidence workspace changed during capture")
        for run in plan["runs"]:
            copied = plan_path.parent / run["adapter_root"] / "source"
            _copy_candidate(bundle, copied)
            if candidate_snapshot_id(copied) != adapter_digest:
                raise ConformanceError("adapter source changed during capture")
        _check_workspace_parent(workspace, parent_fd)
        if capture.stat().st_dev != os.fstat(parent_fd).st_dev:
            # A separate output volume requires a local copy before rename.
            sibling = stack.enter_context(
                tempfile.TemporaryDirectory(dir=workspace.parent, prefix=".tracebook-pair-")
            )
            capture = shutil.copytree(capture, Path(sibling) / "capture", symlinks=True)
            _check_workspace_parent(workspace, parent_fd)
        publish_directory(capture, workspace, parent_fd)
        plan_path = workspace / plan_path.name

    identity = PinnedCandidateIdentity.from_dict(plan["candidate"])
    params = plan["qualification"]
    root = plan_path.parent
    # A workspace may sit inside the calling checkout. Git invoked by a build
    # must stop its upward repository search before reaching that checkout.
    ceiling = capture_env.get("GIT_CEILING_DIRECTORIES")
    capture_env["GIT_CEILING_DIRECTORIES"] = (
        str(root) + os.pathsep + ceiling if ceiling else str(root)
    )
    for run in plan["runs"]:
        _check_clean_capture(root, run, identity.snapshot_id, adapter_digest)
        candidate_dir = root / run["candidate_root"]
        adapter_dir = root / run["adapter_root"] / "source"
        build_dir = root / run["build_root"]
        cache_dir = root / run["cache_root"]
        environment = {
            **capture_env,
            "TRACEBOOK_CANDIDATE_DIR": str(candidate_dir),
            "TRACEBOOK_CANDIDATE_NAME": identity.name,
            "TRACEBOOK_CANDIDATE_REVISION": identity.revision,
            "TRACEBOOK_CANDIDATE_SNAPSHOT": identity.snapshot_id,
            "TRACEBOOK_CANDIDATE_TAG": tag or "",
            "TRACEBOOK_BUILD_DIR": str(build_dir),
            "TRACEBOOK_CACHE_DIR": str(cache_dir),
            "XDG_CACHE_HOME": str(cache_dir),
        }
        with _QualificationOutputReservation(root / run["qualification_dir"]) as reservation:
            executable = adapter_dir / "launch"
            if builder:
                _build_adapter(adapter_dir, environment, build_timeout, run["run_id"])
                if candidate_snapshot_id(candidate_dir) != identity.snapshot_id:
                    raise ConformanceError(f"{run['run_id']} candidate tree changed during build")
                executable = build_dir / "adapter"
                if build_dir not in executable.resolve().parents:
                    raise ConformanceError(
                        f"{run['run_id']} adapter must be built inside its build directory"
                    )
            _require_executable(executable)
            factory = ExternalProcessAdapterFactory(
                [str(executable)],
                cwd=adapter_dir,
                env=environment,
                timeout_seconds=timeout,
                expected_identity=identity,
            )
            result = run_qualification(
                factory,
                profile=params["profile"],
                suite_version=params["suite_version"],
                seed=params["seed"],
                traces=params["traces"],
                events_per_trace=params["events_per_trace"],
                max_minimize_runs=params["max_minimize_runs"],
            )
            report = reservation.write(result)
        status = exit_code_for_artifact(result.to_dict())
        if status:
            return report, status
    return (
        write_evidence_manifest(
            plan_path, expected_revision=revision, expected_plan_id=plan["plan_id"]
        ),
        0,
    )
