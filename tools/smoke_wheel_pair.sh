#!/usr/bin/env bash
# Keep editable installs and pre-existing temporary files out of the proof.
set -euo pipefail
root=$(pwd)
output=${1:-dist}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset PYTHONPATH PYTHONHOME
python -m venv "$work/env"
export PATH="$work/env/bin:$PATH"
shopt -s nullglob
conformance=("$output"/conformance/*.whl)
simulator=("$output"/simulator/*.whl)
if [[ ${#conformance[@]} != 1 || ${#simulator[@]} != 1 ]]; then
    echo 'Expected exactly one built wheel for each distribution' >&2
    exit 1
fi
python -m pip install "${conformance[0]}" "${simulator[0]}[dashboard]"
cd "$work"
python -m pip check
python -c "import pathlib, sys, tracebook; assert pathlib.Path(tracebook.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve())"
python -c "from tracebook.visualization.dashboard import create_dashboard; create_dashboard()"
tracebook-dashboard --demo-simulation --help
python -c "import importlib.metadata as m, tracebook; assert tracebook.__version__ == m.version('tracebook-conformance') == m.version('tracebook-sim')"
tracebook-sim --version
tracebook-benchmark --version
tracebook-dashboard --version
tracebook-web --version
tracebook-corpus --version
tracebook-conformance --version
tracebook-replay "$root/examples/data/sample_events.jsonl" --output replay.json
tracebook-coinbase \
  "$root/examples/data/coinbase_btcusd_l3_snapshot.json" \
  "$root/examples/data/coinbase_btcusd_full.jsonl" \
  --tick-size 0.01 \
  --output coinbase.json
tracebook-corpus sample tracebook-sample-corpus
tracebook-corpus verify tracebook-sample-corpus --output corpus-verify.json
tracebook-conformance sample tracebook-conformance-suite
tracebook-conformance suite \
  tracebook-conformance-suite \
  --output conformance-suite.json \
  --candidate python "$root/examples/conformance_adapter.py"
tracebook-conformance campaign \
  --output-dir tracebook-conformance-campaign \
  --profile fifo-limit-v1 \
  --seed 20260713 \
  --traces 3 \
  --events-per-trace 25 \
  --candidate python "$root/examples/conformance_adapter.py"
python -c "import json; assert json.load(open('replay.json'))['applied_events'] == 5"
python -c "import json; assert json.load(open('coinbase.json'))['normalization']['sequence_complete'] is True"
python -c "import json; assert json.load(open('corpus-verify.json'))['verified'] is True"
python -c "import json; assert json.load(open('conformance-suite.json'))['conformant'] is True"
python -c "import json; p=json.load(open('tracebook-conformance-campaign/campaign.json')); assert p['conformant'] is True and p['generated_events'] == 75 and p['generator_version'] == 2; assert p['campaign_id'] == 'sha256:e091b14fe9774b2715e5544eef78115f34e8bbbd83d5c13936bafb4d44ba0965'; assert p['semantic_coverage']['coverage_ratio'] == 1.0; assert [t['trace_sha256'] for t in p['traces']] == ['sha256:488c68887f5655b927a0b623e2d814afc07c5fd6090cefee0376025bacb5cdd7', 'sha256:0e299394becb4a533b63149e381eb39701c4e6931e3d797fcafa422ee63a6942', 'sha256:cc221ad5ec4a012995d7815c7d2c0f31f91e8d559b0d37eda8dce5877c4c19ab']"

# A one-failure total can hide an entirely new failure. Exercise the installed
# command from outside the repository with two deliberately one-sided builds.
cp -R "$root/examples/revisions" examples-revisions
for option in --output-dir --verify; do
    result=0
    tracebook-conformance compare examples-revisions/{BUY,SELL}.jsonl \
        --baseline-cmd 'python examples-revisions/adapter.py BUY' \
        --candidate-cmd 'python examples-revisions/adapter.py SELL' \
        --reduce-trials 10 "$option" report > compare.json || result=$?
    test "$result" = 1
    python - <<'PY'
import json
from pathlib import Path
from xml.etree import ElementTree as ET

data = json.loads(Path("compare.json").read_bytes())
assert [row["status"] for row in data["cases"]] == ["fixed", "regression"]
assert all(row["reduction"]["retained_positions"] == [2] for row in data["cases"])
assert ET.parse("report/junit.xml").getroot().get("failures") == "1"
PY
done
