"""Readable compatibility review for the 1.x public surface, independent of help text."""

import argparse
import enum
import inspect
import json
from pathlib import Path

import tracebook
from tracebook.conformance.cli import _build_parser
from tracebook.recording import check_order_state

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "docs/contracts"


def signature(obj):
    """Exclude annotations, release identity and Python-specific enum reprs."""
    sig = inspect.signature(obj)
    parameters = []
    for p in sig.parameters.values():
        default = p.default
        if isinstance(default, enum.Enum):
            default = default.value
        if p.name == "engine_version" and default == tracebook.__version__:
            default = "<package version>"
        parameters.append(p.replace(annotation=p.empty, default=default))
    return str(inspect.Signature(parameters))


def python_api():
    api = {"recording.check_order_state": signature(check_order_state)}
    for name in tracebook.__all__:
        obj = getattr(tracebook, name)
        if not inspect.isclass(obj):
            api[name] = signature(obj) if callable(obj) else type(obj).__name__
        elif issubclass(obj, enum.Enum):
            api[name] = {key: value.value for key, value in obj.__members__.items()}
        elif issubclass(obj, Exception):
            api[name] = "exception"
        else:
            api[name] = signature(obj)
            for key in vars(obj):
                if not key.startswith("_"):
                    member = getattr(obj, key)
                    if inspect.isfunction(member) or inspect.ismethod(member):
                        api[name + "." + key] = signature(member)
                    elif isinstance(member, property):
                        api[name + "." + key] = "property"
    return api


def commands(parser, prefix="tracebook"):
    result = {}
    args = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            args.append("subcommand required" if action.required else "subcommand optional")
            for name, child in action.choices.items():
                result.update(commands(child, prefix + " " + name))
        elif action.dest != "help":
            label = "|".join(action.option_strings) or action.dest
            # argparse marks a zero-or-more positional required on some Python minors.
            mandatory = action.required and (
                action.option_strings or action.nargs not in ("*", "?")
            )
            required = "required" if mandatory else "optional"
            count = 1 if action.nargs is None else action.nargs
            choices = "" if not action.choices else " " + ",".join(map(str, action.choices))
            default = action.default
            if isinstance(default, Path):
                default = default.as_posix()
            encoded = json.dumps(default, sort_keys=True)
            args.append(f"{label} {required} {count}{choices} default={encoded}")
    for group in parser._mutually_exclusive_groups:
        rule = "exactly one" if group.required else "at most one"
        members = ["|".join(a.option_strings) or a.dest for a in group._group_actions]
        args.append(f"{rule} of " + ", ".join(members))
    result[prefix] = args
    return result


def baseline():
    return {"python": python_api(), "commands": commands(_build_parser())}


def test_public_contract():
    expected = json.loads((CONTRACTS / "public-v1.json").read_bytes())
    actual = baseline()
    for section in expected:
        assert actual[section] == expected[section], section


def test_native_evidence_contract():
    for tag in ("affected", "control"):
        report = check_order_state(ROOT / "integrations/scaffold_go/iceberg" / f"{tag}.jsonl")
        assert report == json.loads((CONTRACTS / f"{tag}-v1.json").read_bytes())


def test_contract_distinguishes_optional_groups_and_changed_defaults():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--a", action="store_true")
    group.add_argument("--b", type=Path, default=Path("sample"))
    original = commands(parser)
    assert "exactly one of --a, --b" in original["tracebook"]
    assert '--b optional 1 default="sample"' in original["tracebook"]
    group.required = False
    assert commands(parser) != original
    group.required = True
    parser.set_defaults(a=True)
    assert commands(parser) != original
