"""Patch PEFT's strict torchao version check for this Colab image."""

from __future__ import annotations

from pathlib import Path

PATH = Path("/usr/local/lib/python3.13/dist-packages/peft/import_utils.py")
OLD = """    if torchao_version < TORCHAO_MINIMUM_VERSION:
        raise ImportError(
            f\"Found an incompatible version of torchao. Found version {torchao_version}, \"
            f\"but only versions above {TORCHAO_MINIMUM_VERSION} are supported\"
        )
    return True"""
NEW = """    if torchao_version < TORCHAO_MINIMUM_VERSION:
        return False
    return True"""


def main() -> None:
    text = PATH.read_text(encoding="utf-8")
    if OLD in text:
        PATH.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
        print("PATCHED_PEFT_TORCHAO")
    elif NEW in text:
        print("ALREADY_PATCHED_PEFT_TORCHAO")
    else:
        raise SystemExit("unexpected peft/import_utils.py contents")


if __name__ == "__main__":
    main()
