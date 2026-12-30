"""Run directly in the adapter directory with python test_engine.py."""

import unittest
from pathlib import Path


class AdapterChecks(unittest.TestCase):
    def test_native_contract(self):
        from engine import Engine
        from tracebook.scaffold.doctor import diagnose

        report = diagnose(Path(__file__).resolve().parent, Engine)
        for case in report["checks"]:
            with self.subTest(operation=case["name"]):
                self.assertEqual(
                    case["status"],
                    "pass",
                    (case["expectation"], case.get("error") or case.get("divergence")),
                )


if __name__ == "__main__":
    unittest.main()
