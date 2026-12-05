# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every Python and Rust source starts with the project's SPDX license line.

    python scripts/check_spdx.py [FILE ...]   # default: every tracked .py and .rs file
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LINE = "SPDX-License-Identifier: AGPL-3.0-or-later"
COMMENT = {".py": "# ", ".rs": "// "}


def missing(path: Path) -> bool:
    prefix = COMMENT.get(path.suffix)
    if prefix is None:
        return False
    head = path.read_text(encoding="utf-8").splitlines()[:2]
    lines = [h for h in head if not h.startswith("#!")]  # a shebang may come first
    return not lines or lines[0] != prefix + LINE


def main(argv: list[str]) -> int:
    files = argv or subprocess.run(
        ["git", "ls-files", "*.py", "*.rs"], capture_output=True, text=True, check=True
    ).stdout.split()
    bad = [f for f in files if missing(Path(f))]
    for f in bad:
        print(f"{f}: first line must be the comment `{LINE}`")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
