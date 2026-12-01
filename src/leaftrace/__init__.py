"""LeafTrace package metadata and CLI entrypoint."""
from __future__ import annotations

import sys

__version__ = "0.1.0"
DISCLAIMER_CODE = "NON_DIAGNOSTIC_V1"


def main(argv: list[str] | None = None) -> int:
    """Run LeafTrace CLI when called with arguments, or print version summary."""
    from leaftrace.cli.main import main as cli_main

    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(f"LeafTrace {__version__} ({DISCLAIMER_CODE})")
        return 0
    return cli_main(args)
