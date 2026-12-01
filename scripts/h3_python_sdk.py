"""Prepare the bundled CPython headers using the running interpreter's ABI."""
import argparse
import fcntl
from pathlib import Path
import re
import sys
import sysconfig
import tarfile

ARCHIVE = Path(__file__).resolve().parents[1] / "third_party/h3/python-3.11.9-headers.tar.gz"


def prepare(destination):
    if (sys.version_info[:3] != (3, 11, 9) or sys.platform != "linux"
            or sysconfig.get_platform() != "linux-x86_64"):
        raise RuntimeError("The bundled headers require CPython 3.11.9 on Linux x86-64")

    config = sysconfig.get_config_vars()
    if config.get("SIZEOF_VOID_P") != 8 or config.get("Py_ENABLE_SHARED") != 1:
        raise RuntimeError("Unexpected CPython pointer size or shared-library ABI")

    def define(match):
        name = match[1]
        value = config.get(name)
        return f"/* #undef {name} */" if value in (None, "", 0) else f"#define {name} {value}"

    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    include = destination / "Include"
    generated_header = include / "pyconfig.h"
    lock_path = destination.with_name(destination.name + ".lock")
    with lock_path.open("a") as lock, tarfile.open(ARCHIVE, "r:gz") as archive:
        fcntl.flock(lock, fcntl.LOCK_EX)
        headers = [member for member in archive.getmembers()
                   if member.isfile() and member.name.startswith("Include/")]
        template = archive.extractfile("pyconfig.h.in").read().decode("utf-8")
        generated = re.sub(r"^#undef ([A-Za-z_][A-Za-z0-9_]*)$", define, template, flags=re.M)
        if (generated_header.is_file() and generated_header.read_text() == generated
                and all((destination / item.name).is_file()
                        and (destination / item.name).stat().st_size == item.size
                        for item in headers)):
            return include

        # The provisioned workspace can reject directory renames. Serialize
        # extraction and recheck the entire bundle after any interrupted run.
        destination.mkdir(exist_ok=True)
        archive.extractall(destination, filter="data")
        generated_header.write_text(generated, encoding="utf-8")
    return include


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(prepare(parser.parse_args().destination))
