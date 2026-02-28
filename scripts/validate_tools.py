#!/usr/bin/env python3
"""
Validate all registered tools. Run before deploy for high success rate.
Exit 0 if all pass, 1 if any fail.
Usage: python scripts/validate_tools.py (from project root)
"""

import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuro_symbolic.tool_registry import get_toolbox
from neuro_symbolic.tool_onboarding import validate_all_tools


def main() -> int:
    toolbox = get_toolbox()
    results = validate_all_tools(toolbox)
    failed = 0
    for name, r in results.items():
        status = "✅" if r.success else "❌"
        print(f"{status} {name}")
        for e in r.errors:
            print(f"   ERROR: {e}")
        for w in r.warnings:
            print(f"   WARN:  {w}")
        if not r.success:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
