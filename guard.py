#!/usr/bin/env python3
"""
Integrity guard, checks physics purity and correctness.

This guard enforces that:
  1. No outcome-fitted constants enter the physics set (raytrace.constants check).
  2. All correctness gates pass (run_all.py: engine vs analytic, round-trips, etc.).

Usage:  python guard.py
Exit 0 = pass, non-zero = fail.
"""
import os, sys, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    # 1. Purity: zero outcome-fitted constants
    from raytrace import constants
    try:
        constants.assert_no_outcome_fitting()
    except AssertionError as e:
        print(f"GUARD FAIL (purity): {e}")
        return 1
    if constants.provisional_constants():
        print(f"GUARD WARN: provisional constants present: {constants.provisional_constants()}")

    # 2. Correctness: the full regression suite
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_all.py")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("GUARD FAIL (correctness): run_all.py did not pass")
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        return 1

    print("GUARD PASS: purity + correctness intact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
