#!/usr/bin/env python3
"""Probe the running python3 against a .python-version floor.

Shell gates (doctor.sh, test-python.sh) read the floor from
`.python-version` and need three facts: whether this interpreter meets
it, its dotted version, and whether it is too old. Keeping the version
comparison in one small script means the two gates cannot drift (one
compared the full tuple, the other an exit code) and no shell script
embeds Python via `-c`.

Usage:
    python3 scripts/python_floor.py meets <floor>   # exit 0 iff met
    python3 scripts/python_floor.py version          # print 3.11.2
"""

from __future__ import annotations

import sys


def _two_part(text: str) -> tuple[int, int]:
    parts = text.strip().split(".")[:2]
    return (int(parts[0]) if parts else 0, int(parts[1]) if len(parts) > 1 else 0)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("python_floor: usage: python_floor.py meets <floor> | version", file=sys.stderr)
        return 2
    if argv[1] == "version":
        print(".".join(map(str, sys.version_info[:3])))
        return 0
    if argv[1] == "meets":
        if len(argv) < 3:
            print("python_floor: meets needs a floor version", file=sys.stderr)
            return 2
        try:
            floor = _two_part(argv[2])
        except ValueError:
            print(f"python_floor: unparsable floor {argv[2]!r}", file=sys.stderr)
            return 2
        return 0 if sys.version_info[:2] >= floor else 1
    print(f"python_floor: unknown command {argv[1]!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
