# Review two qualification captures

Use `evidence-diff` to check two revisions of one engine against the same
[qualification workload](conformance.md). Supply the expected revisions from
your release records or Git checkout. Read them independently of the packets
under review.

```bash
tracebook-conformance evidence-diff ./before ./after \
  --baseline-revision "$OLD_COMMIT" --candidate-revision "$NEW_COMMIT" \
  --output ./review.json
```

Each input can be a workspace, its `evidence-plan.json`, or a saved manifest in
that workspace. Keep the plan, captured trees, and qualification bundles together.
A workspace or plan also checks the default `evidence-manifest.json` if present.
Passing a specific manifest selects that receipt instead. Verification rebuilds the
manifest from both runs and compares the saved bytes to it. No candidate or build
runs during the comparison.

For independent pins, use `--baseline-snapshot` and `--candidate-snapshot` for
source tree IDs or `--baseline-manifest-id` and `--candidate-manifest-id` for
manifest IDs. Each takes a `sha256:` identifier. Requiring a manifest ID also
requires a successful pair. A stopped run with this pin returns exit 2
without a comparison. Add `--json` for machine-readable stdout. The optional
`--output` file must be new and outside both captures.

## Interpret the review

| Exit | Meaning | Next step |
| --- | --- | --- |
| 0 | Both pairs verified against the same workload. | Check changed source paths and metadata before attributing a revision change to engine code. |
| 1 | At least one stopped qualification recorded semantic drift. | Inspect the case or trace, event, and field. Reproduce the failure with the pinned build. |
| 2 | An operational failure, invalid input, or output error prevented a clean comparison. | Check the side-specific error, adapter, source pin, or unfinished publication. |

A stopped run supplies diagnostics only. Its manifest ID is null. A failure
during run 2 is reported as such even if run 1 passed. An invalid pair cannot
produce a comparison file. A structurally consistent adapter error can produce
one with exit 2. Check `both_verified` before accepting evidence.

The JSON includes the supplied pins, fresh identifiers, relative source changes,
fixed cases, all 25 planned generated traces, and the compared prefix on each side.
A trace marked `not-run` contributes no observations. Different prefix lengths
can change coverage counts. The counts measure exercised reference behavior. Source changes include file
digests, sizes, link entries and executable bits. They exclude Git metadata and
cannot establish whether the adapter or compiler used other files.
The comparison checks recorded failure projections and reduction files without
repeating the candidate execution or proving minimality. A matching digest alone
cannot authenticate a source revision or establish which build caused drift.

The `diff_id` covers the comparison object with that field omitted, encoded as
sorted, compact UTF-8 JSON with non-ASCII characters preserved. Review reports
may contain file names and recorded adapter diagnostics. Inspect them before sharing.

## Try a local regression

With Tracebook installed, run this Python example on Linux or macOS. It creates a
temporary Git repository with a matching adapter and a second revision that rejects
orders for ALPHA. The same launcher loads each captured implementation. The script
leaves the two workspaces and JSON report in the printed temporary directory.

```python
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tracebook.conformance.cli import main

root = Path(tempfile.mkdtemp(prefix="tracebook-review-"))
repo = root / "engine"
repo.mkdir()
print(root)
local = subprocess.check_output(
    ["git", "rev-parse", "--local-env-vars"], text=True
).splitlines()
git_env = {key: value for key, value in os.environ.items() if key not in local}


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, env=git_env
    ).strip()


def commit(body):
    (repo / "engine.py").write_text(body, encoding="utf-8")
    git("add", "engine.py")
    git("-c", "user.name=Demo", "-c", "user.email=demo@example.org",
        "-c", "commit.gpgsign=false", "commit", "-qm", "Change order policy")
    return git("rev-parse", "HEAD")


git("init", "-q")
before = commit("def observe(event, result):\n    return result\n")
after = commit("""from dataclasses import replace
from tracebook.conformance import Outcome

def observe(event, result):
    if event.symbol == "ALPHA":
        return replace(result, outcome=Outcome("rejected", "INVALID_ORDER"))
    return result
""")

adapter = root / "launch"
adapter.write_text(f"#!{sys.executable}\n" + """import os
import runpy
from pathlib import Path
from tracebook.conformance import EngineMetadata, ReferenceEngineAdapter, serve_stdio

env = os.environ
engine = Path(env["TRACEBOOK_CANDIDATE_DIR"]) / "engine.py"
observe = runpy.run_path(str(engine))["observe"]

class Demo(ReferenceEngineAdapter):
    def __init__(self, config):
        super().__init__(config)
        self.metadata = EngineMetadata(
            env["TRACEBOOK_CANDIDATE_NAME"], "1", "Python",
            env["TRACEBOOK_CANDIDATE_REVISION"], env["TRACEBOOK_CANDIDATE_SNAPSHOT"]
        )

    def apply(self, event, index):
        return observe(event, super().apply(event, index))

raise SystemExit(serve_stdio(Demo))
""", encoding="utf-8")
adapter.chmod(0o755)

for revision, label, expected in [(before, "before", 0), (after, "after", 1)]:
    status = main([
        "qualify-pair", str(repo), "--adapter", str(adapter),
        "--candidate-name", "demo/matcher", "--candidate-revision", revision,
        "--workspace", str(root / label),
    ])
    if status != expected:
        raise RuntimeError(f"Unexpected {label} qualification exit {status}")

raise SystemExit(main([
    "evidence-diff", str(root / "before"), str(root / "after"),
    "--baseline-revision", before, "--candidate-revision", after,
    "--output", str(root / "review.json"),
]))
```

The example exits 1. The three fixed cases still match. Trace 1 records an
outcome difference at the first event, leaving 24 planned traces without a
comparison. Open `after/runs/run-1/qualification/reduced.jsonl` to inspect
the one order needed to reproduce the recorded rejection.
