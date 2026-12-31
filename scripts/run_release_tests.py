"""Run the suite with an explicit policy for separately distributed benchmark data."""
import argparse
from pathlib import Path
import unittest
import sys

DATA_ONLY_SKIPS={
    "Optional aggregate benchmark files not installed.",
    "Reserve delivered separately/not public",
    "Fresh external data prepared separately",
}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--profile",choices=["public","full"],required=True)
    args=cli.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    suite=unittest.defaultTestLoader.discover(str(root/"tests"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    unexpected=[(str(test),reason) for test,reason in result.skipped
                if args.profile=="full" or reason not in DATA_ONLY_SKIPS]
    print(f"Profile={args.profile}; executed={result.testsRun-len(result.skipped)}; skipped={len(result.skipped)}")
    if unexpected:print("Unexpected skips:",unexpected)
    return 0 if result.wasSuccessful() and not unexpected and result.testsRun>0 else 1

if __name__=="__main__":
    raise SystemExit(main())
