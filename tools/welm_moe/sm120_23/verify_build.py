"""Compare exported launch interfaces and SM120 machine code to the shipped binaries."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from elftools.elf.elffile import ELFFile

ROOT = Path(__file__).resolve().parent

def inspect(path):
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        exports = {sym.name for sym in elf.get_section_by_name(".dynsym").iter_symbols()
                   if sym["st_info"]["type"] == "STT_FUNC" and sym["st_shndx"] != "SHN_UNDEF"
                   and sym["st_info"]["bind"] == "STB_GLOBAL"}
    code = Counter()
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["cuobjdump", "--extract-elf", "all", str(path.resolve())],
                       cwd=work, check=True, capture_output=True)
        for cubin in Path(work).glob("*.sm_120.cubin"):
            with cubin.open("rb") as stream:
                for section in ELFFile(stream).iter_sections():
                    if section.name.startswith(".text."):
                        code[(section.name, hashlib.sha256(section.data()).digest())] += 1
    return exports, code

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["library", "export_match", "reference_text_sections", "matching_text_sections", "extra_text_sections"])
    success = True
    for ref in sorted((ROOT / "overlay").rglob("*.so"), key=lambda f: f.name):
        api, code = inspect(ref)
        if not code and ref.name != "vmm.so":
            raise ValueError(f"No SM120 device code found in {ref.name}")
        new_api, new_code = inspect(args.build_dir / ref.name)
        writer.writerow([ref.name, api == new_api, sum(code.values()), sum((code & new_code).values()),
                         sum((new_code - code).values())])
        success &= api == new_api and code == new_code
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
