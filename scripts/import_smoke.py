"""Import smoke: every docmind_ft module imports cleanly (P0-4).

Run in CI with requirements-smoke.txt (CPU torch). Catches import-time
breakage in the training/eval path that the unit job (which installs
only requirements-ci.txt, without the ML stack) cannot see. Exits
non-zero on the first failure.
"""

import importlib
import pkgutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import docmind_ft  # noqa: E402


def main() -> int:
    names = sorted(m.name for m in pkgutil.iter_modules(docmind_ft.__path__))
    imported = 0
    for name in names:
        if name == "vendor":
            continue
        importlib.import_module(f"docmind_ft.{name}")
        print(f"import ok: docmind_ft.{name}")
        imported += 1
    print(f"import smoke OK ({imported} modules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
