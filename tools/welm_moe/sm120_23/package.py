"""Verify the measured overlay and write a runtime archive for restore.py."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT / "overlay"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help="new runtime archive; omit to verify only")
    parser.add_argument("--built-dir", type=Path, help="package all locally rebuilt libraries")
    args = parser.parse_args()
    if args.built_dir and not args.archive:
        parser.error("--built-dir requires an archive output path")
    manifest = json.loads((OVERLAY / "moe_files.json").read_text())
    files = manifest["files"]
    actual = {p.relative_to(OVERLAY).as_posix() for p in OVERLAY.rglob("*") if p.is_file()}
    if actual != set(files) | {"moe_files.json"}:
        raise ValueError("Overlay file list differs from the release manifest")
    libraries = {path for path in files if path.endswith(".so")}
    recipes = json.loads((ROOT / "kernels.json").read_text())
    if len(libraries) != 23 or {Path(p).stem for p in libraries} != set(recipes):
        raise ValueError("Library list differs from the release recipes")
    if args.built_dir and {p.name for p in args.built_dir.glob("*.so")} != {Path(p).name for p in libraries}:
        raise ValueError("Build directory must contain exactly the 23 release libraries")
    sources = {}
    for name, entry in files.items():
        path = OVERLAY / name
        if digest(path) != entry["measured_sha256"]:
            raise ValueError(f"Release checksum differs: {name}")
        if name in libraries and args.built_dir:
            path = args.built_dir / path.name
            entry["measured_sha256"] = digest(path)
        sources[name] = path
    if args.archive:
        with tempfile.NamedTemporaryFile(dir=args.archive.parent, suffix=".tar.gz") as temp:
            with tarfile.open(fileobj=temp, mode="w:gz") as tar:
                for name, path in sources.items():
                    tar.add(path, arcname=name, recursive=False)
                data = json.dumps(manifest, indent=2).encode()
                entry = tarfile.TarInfo("moe_files.json")
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
            temp.flush()
            os.chmod(temp.name, 0o644)
            os.link(temp.name, args.archive)
    print(f"Verified {len(files)} release files, including {len(libraries)} libraries.")

if __name__ == "__main__":
    main()
