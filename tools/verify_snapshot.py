"""Verify every listed file and report unlisted files. No external packages needed."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS"


def main():
    expected, errors = {}, []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = ROOT / rel
        if (rel in expected or not path.resolve().is_relative_to(ROOT)
                or path.is_symlink() or path.relative_to(ROOT).as_posix() != rel):
            raise ValueError(f"Invalid entry: {rel}")
        expected[rel] = digest
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"Missing or modified  {rel}")
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts or path == MANIFEST:
            continue
        if path.is_symlink() or (path.is_file() and rel.as_posix() not in expected):
            errors.append(f"Unexpected file  {rel}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Snapshot verified. All {len(expected)} files match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
