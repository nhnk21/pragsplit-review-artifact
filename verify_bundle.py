"""Verify the complete expanded review bundle against its SHA-256 inventory."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    checked = 0
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing or invalid path: {relative}")
        with path.open("rb") as source:
            digest = sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {relative}")
        checked += 1
    print(f"PASS: {checked} files verified")


if __name__ == "__main__":
    main()
