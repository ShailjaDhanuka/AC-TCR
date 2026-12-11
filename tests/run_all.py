#!/usr/bin/env python
"""
tests/run_all.py -- run the whole validation suite in order.

  test_thresholds.py       unit tests of the rule itself; no data needed
  test_labelling_rules.py  is the shipped aggregation and cut the right one?
  test_model_validity.py   is the model measuring biology or an artefact?
  test_input_contract.py   does malformed input fail loudly instead of
                           producing a plausible-looking wrong number?
                           (skipped unless the example dataset is built)

Usage:  python tests/run_all.py [--results-dir ...] [--output-dir ...]
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    root = HERE.parent
    ap.add_argument("--results-dir", default=str(root / "results" / "training"))
    ap.add_argument("--output-dir", default=str(root / "results" / "validation"))
    ap.add_argument("--quick", action="store_true",
                    help="fewer bootstrap and permutation draws")
    a = ap.parse_args()

    data_args = ["--results-dir", a.results_dir, "--output-dir", a.output_dir]
    steps = [
        ("unit tests of the classification rule", HERE / "test_thresholds.py", []),
        ("labelling-rule comparison", HERE / "test_labelling_rules.py",
         data_args + (["--n-boot", "200"] if a.quick else [])),
        ("model validity checks", HERE / "test_model_validity.py",
         data_args + (["--n-perm", "100"] if a.quick else [])),
        ("input contract", HERE / "test_input_contract.py", []),
    ]

    failed = []
    for title, script, extra in steps:
        print(f"\n{'#' * 78}\n# {title}\n{'#' * 78}")
        r = subprocess.run([sys.executable, str(script), *extra])
        if r.returncode != 0:
            failed.append(script.name)

    print(f"\n{'#' * 78}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"All {len(steps)} steps passed. Results in {a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
