"""Build one release library or the complete SM120 set in a separate directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent

def main():
    recipes = json.loads((ROOT / "kernels.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=sorted(recipes), action="append")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT / "overlay"):
        parser.error("Choose a build directory outside the measured overlay")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        parser.error("CUDA nvcc is required")
    dest.mkdir(parents=True, exist_ok=True)

    def compile_lib(name):
        recipe = recipes[name]
        flags = ["-std=c++17", "-O3", "-arch=sm_120", "--shared", "-Xcompiler", "-fPIC"]
        if name == "vmm":
            flags.append("-L" + str(Path(nvcc).resolve().parents[1] / "lib64/stubs"))
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            output = Path(scratch) / (name + ".so")
            cmd = [nvcc, *flags, *recipe["flags"], str(ROOT / recipe["source"]), "-o", str(output)]
            log = dest / (name + ".log")
            with log.open("w") as f:
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"{name} failed, see {log}")
            output.replace(dest / output.name)
        print(name, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compile_lib, dict.fromkeys(args.only or recipes)))

if __name__ == "__main__":
    main()
