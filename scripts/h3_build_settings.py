"""Reuse platform compiler settings while their files and interpreter match.

Compilation and the final native import/origin audit still run every time.
Receipts use presence, size and mtime, without content hashes.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def metadata(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def inputs(torch_dir, pybind_dir):
    paths = [Path(__file__), Path(sys.executable), Path(sys.executable).resolve(),
             torch_dir / "__init__.py", torch_dir / "version.py",
             pybind_dir / "pybind11" / "pybind11.h"]
    paths.extend(sorted(torch_dir.glob("_C*.so")))
    paths.extend(sorted((torch_dir / "lib").glob("*.so*")))
    if not any(p.name.startswith("_C") for p in paths):
        raise RuntimeError("Platform Torch native extension missing")
    return dict(python=sys.version, include=os.environ.get("H3_PYTHON_SDK_INCLUDE"),
                files=[metadata(p) for p in paths])


def cached_values(receipt, current):
    try:
        previous = json.loads(Path(receipt).read_text())
        values = previous["values"]
        if (previous["inputs"] == current and isinstance(values, list) and len(values) == 6
                and all(isinstance(v, str) and "\n" not in v for v in values)):
            return values
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    include = os.environ.get("PYBIND11_INCLUDE")
    if not include:
        import pybind11
        include = pybind11.get_include()
    pybind_dir = Path(include).resolve()
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        raise RuntimeError("Platform Torch missing")
    torch_dir = Path(spec.origin).resolve().parent
    current = inputs(torch_dir, pybind_dir)
    values = cached_values(args.receipt, current)
    if values is None:
        import torch
        if not torch.version.hip:
            raise RuntimeError("The selected Python must contain platform Hygon Torch")
        values = [current["include"] or "", str(pybind_dir),
                  str(int(torch._C._GLIBCXX_USE_CXX11_ABI)), str(torch_dir / "lib"),
                  str(torch.__version__), str(torch.version.hip)]
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        partial = args.receipt.with_suffix(".partial")
        partial.write_text(json.dumps(dict(inputs=current, values=values), indent=2))
        partial.replace(args.receipt)
        print("H3_BUILD_SETTINGS_RECORDED", file=sys.stderr, flush=True)
    else:
        print("H3_BUILD_SETTINGS_REUSED", file=sys.stderr, flush=True)
    print("\n".join(values))


if __name__ == "__main__":
    main()
