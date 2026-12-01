"""Export a complete offline release and save bounded outputs to AFS."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
import time

from h3_source_identity import source_identity

MiB = 1024 ** 2
LIMIT = 4 * 1024 ** 3


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def file_row(path, name):
    return dict(path=name, size=path.stat().st_size)


def verify(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        raise RuntimeError("Missing or wrong-size delivery file: " + str(path))


def safe_relative(name):
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise RuntimeError("Unsafe delivery path: " + name)
    return p


def copy_evidence(source, target, revision):
    manifest_path = source / "saved-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    invocation = json.loads((source / "invocation.json").read_text(encoding="utf-8"))
    evaluation = json.loads((source / "evaluation.json").read_text(encoding="utf-8"))
    official = evaluation["official_result"]
    if (manifest["state"] != "saved" or manifest["pipeline_rc"] != 0
            or invocation["mode"] != "check"
            or invocation["source_identity"]["git_head"] != revision
            or evaluation["state"] != "complete"
            or not (official["size_pass"] and official["length_pass"])):
        raise RuntimeError("Submission evidence must come from a successful check of " + revision)
    rows = {row["path"]: row for row in manifest["files"]}
    required = ("result.mp4", "generation.log", "workflow.log", "invocation.json",
                "evaluation.json", "native-check.json", "submission-status.json",
                "compare/compare.log")
    if len(rows) != len(manifest["files"]) or any(name not in rows for name in required):
        raise RuntimeError("Saved output manifest is incomplete")
    copied = []
    for name in required:
        relative = safe_relative(name)
        path = source / relative
        verify(path, rows[name])
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        with destination.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        copied.append({**rows[name], "sha256": digest})
    write_json(target / "manifest.json", dict(revision=revision, saved_at=manifest["saved_at"],
                                              official_result=official, files=copied))


def package(repo, wheelhouse, output, evidence=None):
    from h3_bootstrap import verify_assets, wheel_input
    from h3_source_stage import source_rows

    repo, output = (Path(p).resolve() for p in (repo, output))
    wheelhouse = (Path(wheelhouse).resolve() if wheelhouse is not None
                  else repo / "third_party/offline-wheels")
    if output.exists():
        raise RuntimeError("Delivery output must be new")
    identity = source_identity(repo)
    if identity["kind"] != "git_checkout" or identity["git_status"] != "":
        raise RuntimeError("Package requires a clean Git checkout at the intended release commit")
    revision = identity["git_head"]
    # The vendored dependencies contain paths longer than Windows MAX_PATH.
    display_output = output
    if os.name == "nt" and not str(output).startswith("\\\\?\\"):
        path = str(output)
        output = Path("\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".h3-package-", dir=output.parent) as scratch:
        root = Path(scratch)
        release = root / "release"
        release.mkdir()
        archive = root / "release.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", revision],
                           stdout=stream, check=True)
        with tarfile.open(archive) as bundle:
            for member in bundle:
                relative = safe_relative(member.name)
                if relative.parts[0] in ("dev", ".git", "result", "results", "tests"):
                    continue
                if member.isdir():
                    continue
                if not member.isfile():
                    raise RuntimeError("Unsupported delivery member: " + member.name)
                path = release / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
                path.chmod(member.mode)
        archive.unlink()

        if (release / ".h3-release").read_text(encoding="ascii").strip() != revision:
            raise RuntimeError("Release marker differs from the exported commit")
        wheels = json.loads((release / "requirements/h3_linux_cp311.lock.json")
                            .read_text(encoding="utf-8"))["wheels"]
        if wheelhouse != repo / "third_party/offline-wheels":
            directory = release / "third_party/offline-wheels"
            directory.mkdir(parents=True, exist_ok=True)
            for row in wheels:
                relative = safe_relative(row["filename"])
                verify(wheelhouse / relative, row)
                shutil.copyfile(wheelhouse / relative, directory / relative)

        rows = source_rows(release)
        verify_assets(release)
        wheel_input(release / "third_party/offline-wheels", wheels)
        for name in ("upload.md", "fl2va_upstream_baseline_diff.md", "build_dependencies.md", "reference.md"):
            if not (release / "doc" / name).is_file():
                raise RuntimeError("Release is missing doc/" + name)
        if evidence is not None:
            copy_evidence(evidence.resolve(), release / "example-output", revision)
        release.rename(output)
    print(f"H3_PACKAGE_READY {revision} {len(rows)} source files {len(wheels)} wheels {display_output}", flush=True)


def storage_snapshot(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    storage = data.get("storage", data)
    usage = storage["usage"]
    sampled = usage["sampled_at"]
    if isinstance(sampled, str):
        try:
            sampled = float(sampled)
        except ValueError:
            sampled = datetime.fromisoformat(sampled.replace("Z", "+00:00")).timestamp()
    if usage.get("complete") is not True or usage.get("over_quota") or not 0 <= time.time() - sampled <= 900:
        raise RuntimeError("AFS API snapshot must be complete, below quota, and at most 15 minutes old")
    return dict(used=int(usage["bytes"]), limit=min(int(storage["bytes"]), LIMIT),
                sampled_at=sampled, pending=sum(int(x["size"]) for x in storage.get("pending_uploads", [])))


def destination():
    afs = Path(os.environ["IFAB_AFS_HOME"]).resolve()
    requested = Path(os.environ["H3_AFS_OUTPUT_DIR"])
    path = requested.resolve()
    if path == afs or not path.is_relative_to(afs) or path.exists() or requested.is_symlink():
        raise RuntimeError("H3_AFS_OUTPUT_DIR must be a NEW directory inside personal AFS")
    package_dir = Path(os.environ["H3_DELIVERY_DIR"]).resolve()
    results = package_dir / "result"
    if path.is_relative_to(package_dir) or requested.absolute().is_relative_to(results):
        if path == results or not path.is_relative_to(results):
            raise RuntimeError("Write only to a new run directory under the package result directory")
    return path


def reserve(run):
    dest = destination()
    cap = int(os.environ.get("H3_AFS_OUTPUT_CAP_MIB", "128")) * MiB
    if not MiB <= cap <= 512 * MiB:
        raise RuntimeError("Invalid AFS output budget")
    # An API snapshot is optional. Never invent a zero-usage account baseline.
    snapshot = os.environ.get("H3_AFS_INFO_JSON")
    baseline = storage_snapshot(snapshot) if snapshot else None
    peak = None
    if baseline is not None:
        if min(baseline["used"], baseline["pending"]) < 0:
            raise RuntimeError("Invalid AFS budget")
        peak = baseline["used"] + baseline["pending"] + cap + 32 * MiB
        if peak > baseline["limit"]:
            raise RuntimeError("AFS 4 GiB budget exceeded; free space before starting")
    write_json(Path(run) / "afs-reservation.json",
               dict(destination=str(dest), baseline=baseline, cap=cap, peak=peak,
                    quota_checked=baseline is not None,
                    note="Bounded output size; account quota checked only with an explicit API snapshot"))
    print("H3_AFS_OUTPUT_RESERVED", cap, "destination", dest, flush=True)


def persist(run, rc):
    run = Path(run).resolve()
    reservation = json.loads((run / "afs-reservation.json").read_text())
    dest = destination()
    if str(dest) != reservation["destination"]:
        raise RuntimeError("AFS destination changed after reservation")
    files = sorted(p for p in run.rglob("*") if p.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(run) for p in files):
        raise RuntimeError("Unsafe output file")
    rows = [file_row(p, p.relative_to(run).as_posix()) for p in files]
    total = sum(x["size"] for x in rows)
    if total + MiB > reservation["cap"]:
        raise RuntimeError("Output exceeds reserved AFS budget; retained on node: " + str(run))
    dest.mkdir(parents=True, exist_ok=False)
    for row in rows:
        target = dest / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(run / row["path"], partial)
        verify(partial, row)
        partial.replace(target)
    write_json(dest / "saved-manifest.json", dict(state="saved", pipeline_rc=rc,
               saved_at=datetime.now(timezone.utc).isoformat(), files=rows, bytes=total))
    print("H3_AFS_SAVED", dest, "pipeline_rc", rc, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("package")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--wheelhouse", type=Path, help="override the committed offline wheel directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--evidence", type=Path, help="saved check output for this exact release commit")
    for name in ("reserve", "persist"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        if name == "persist":
            p.add_argument("--rc", type=int, required=True)
    a = parser.parse_args()
    if a.command == "package":
        package(a.repo, a.wheelhouse, a.output, a.evidence)
    elif a.command == "reserve":
        reserve(a.run)
    elif a.command == "persist":
        persist(a.run, a.rc)


if __name__ == "__main__":
    main()
