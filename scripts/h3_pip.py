"""Run offline pip without probing restricted OS marketing metadata."""
import ensurepip
import mimetypes
import os
from pathlib import Path
import sys

bundled = Path(ensurepip.__file__).with_name("_bundled")
wheels = list(bundled.glob("pip-*.whl"))
if len(wheels) != 1:
    raise RuntimeError(f"Expected one bundled pip wheel in {bundled}")
sys.path.insert(0, str(wheels[0]))
os.environ["PIP_CONFIG_FILE"] = os.devnull
# Offline wheel file URLs use built-in MIME types; the platform restricts /etc.
mimetypes.knownfiles.clear()
mimetypes.init()

from pip._vendor import distro

distro.name = lambda *args, **kwargs: ""
distro.version = lambda *args, **kwargs: ""
distro.codename = lambda *args, **kwargs: ""

from pip._internal.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
