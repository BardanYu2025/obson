"""Verify a downloaded stage archive or restore it into a fresh directory."""

import argparse
from pathlib import Path
from .assets import restore_package, verify_package


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--restore-to", type=Path)
    args = parser.parse_args()
    result = (
        restore_package(args.archive, args.restore_to)
        if args.restore_to
        else verify_package(args.archive)
    )
    print(result)


if __name__ == "__main__":
    main()
