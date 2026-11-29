"""Compatibility entry point. Prefer `seanmf train` or `seanmf run`."""

import sys
from seanmf.cli import main as cli_main


def main(argv=None):
    return cli_main(["train", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
