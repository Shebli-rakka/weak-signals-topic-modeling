#!/usr/bin/env python3
import argparse
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument(
    "--manifest",
    type=Path,
    default=Path("provenance/canonical_embeddings_sha256.tsv"),
)
args = parser.parse_args()

root = args.root.resolve()
manifest = args.manifest.resolve()

if not root.is_dir():
    raise SystemExit(f"MISSING_ROOT={root}")
if not manifest.is_file():
    raise SystemExit(f"MISSING_MANIFEST={manifest}")

expected = {}

for number, raw_line in enumerate(
    manifest.read_text(encoding="utf-8").splitlines(), start=1
):
    fields = raw_line.split("\t")
    if len(fields) != 4:
        raise SystemExit(f"INVALID_MANIFEST_LINE={number}")

    topic, relative, size_text, expected_hash = fields
    key = Path(topic) / relative

    if key.is_absolute() or ".." in key.parts:
        raise SystemExit(f"UNSAFE_PATH={key}")
    if key in expected:
        raise SystemExit(f"DUPLICATE_PATH={key}")

    expected[key] = (int(size_text), expected_hash)

actual = {
    path.relative_to(root)
    for path in root.rglob("*")
    if path.is_file()
}

missing = sorted(expected.keys() - actual, key=str)
unexpected = sorted(actual - expected.keys(), key=str)

if missing:
    raise SystemExit("MISSING_FILES=" + ",".join(map(str, missing)))
if unexpected:
    raise SystemExit("UNEXPECTED_FILES=" + ",".join(map(str, unexpected)))

for relative, (expected_size, expected_hash) in sorted(
    expected.items(), key=lambda item: str(item[0])
):
    path = root / relative

    if path.stat().st_size != expected_size:
        raise SystemExit(f"SIZE_MISMATCH={relative}")

    if sha256(path) != expected_hash:
        raise SystemExit(f"SHA256_MISMATCH={relative}")

print("CANONICAL_EMBEDDINGS_VALID=YES")
print(f"FILES={len(expected)}")
print(f"ROOT={root}")
