"""Skip repeated installs only while recorded build inputs/outputs are intact.

Native compilation always runs first. This receipt uses presence, size, mtime,
and symlink targets; it never hashes files or assumes a missing file is valid.
"""
import argparse
import json
import os
from pathlib import Path


def metadata(path):
    stat = path.stat()
    result = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if path.is_symlink():
        result["link"] = os.readlink(path)
    return result


def snapshot(source, install, component):
    source, install = Path(source).resolve(), Path(install).resolve()
    built = source / component / "build/linux/x86_64/release"
    inputs = {str(p): metadata(p) for p in built.iterdir()
              if p.is_file() and p.suffix in (".a", ".so")}
    if not inputs:
        raise RuntimeError("No built library artifacts: " + str(built))
    outputs = {}
    module = source / component / "python" / ("infinicore" if component == "InfiniCore" else "infinilm")
    native_dir = module / "lib"
    modules = list(native_dir.glob("_infini*.so"))
    if not modules:
        raise RuntimeError("No installed Python native module: " + str(native_dir))
    for p in modules:
        outputs[str(p)] = metadata(p)
    if component == "InfiniCore":
        for p in (source / "InfiniCore/include").rglob("*"):
            if p.is_file():
                inputs[str(p)] = metadata(p)
        for p in install.rglob("*"):
            if p.is_file():
                outputs[str(p)] = metadata(p)
        for name in ("libinfiniop.so", "libinfinirt.so", "libinfiniccl.so", "libinfinicore_cpp_api.so"):
            if not (install / "lib" / name).is_file():
                raise RuntimeError("Installed library missing: " + name)
        for name in ("infiniop.h", "infinicore.hpp"):
            if not (install / "include" / name).is_file():
                raise RuntimeError("Installed header missing: " + name)
    return dict(component=component, source=str(source), install=str(install),
                inputs=inputs, outputs=outputs, integrity="presence_size_mtime_symlink")


def reusable(receipt, current):
    try:
        previous = json.loads(Path(receipt).read_text())
        return previous == current
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "record"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--install", type=Path, required=True)
    parser.add_argument("--component", choices=("InfiniCore", "InfiniLM"), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    try:
        current = snapshot(args.source, args.install, args.component)
    except (OSError, RuntimeError) as error:
        if args.mode == "record":
            raise
        print("H3_INSTALL_REQUIRED", args.component, str(error), flush=True)
        return 1
    if args.mode == "check":
        if reusable(args.receipt, current):
            print("H3_INSTALL_REUSED", args.component, "integrity=presence_size_mtime_symlink", flush=True)
            return 0
        print("H3_INSTALL_REQUIRED", args.component, flush=True)
        return 1
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    temp = args.receipt.with_suffix(".partial")
    temp.write_text(json.dumps(current, indent=2))
    temp.replace(args.receipt)
    print("H3_INSTALL_RECORDED", args.component, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
