"""Record submission inputs, official comparison text and output fingerprints."""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import sys
from h3_source_identity import source_identity


GENERATION_OPTIONS = {
    "prompt": "text",
    "requested_steps": "steps",
    "seed": "seed",
    "num_frames": "num-frames",
    "width": "width",
    "height": "height",
}


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

def parse_report(text):
    final = text.rsplit("[result] MiniMax-H3 video comparison", 1)
    if len(final) != 2:
        raise ValueError("Official final comparison report is missing")
    text = final[1]
    size = re.search(r"^\s+Size:\s+(PASS|FAIL)\b", text, re.M)
    length = re.search(r"^\s+Length:\s+(PASS|FAIL)\b", text, re.M)
    ssim = re.search(r"^\s+Average SSIM:\s+(-?\d+(?:\.\d+)?)%", text, re.M)
    if not re.search(r"^\s+FL2VA\s*$", text, re.M) or not all((size, length, ssim)):
        raise ValueError("Official FL2VA Size/Length/SSIM result is incomplete")
    return dict(size_pass=size[1] == "PASS", length_pass=length[1] == "PASS",
                average_ssim_percent=float(ssim[1]), ssim_threshold=None)

def resolve_options(argv):
    parser = argparse.ArgumentParser(
        prog="bash run_submission.sh",
        description="Generate FL2VA and save to AFS. A matching public case is "
                    "automatically scored against the bundled reference.",
        allow_abbrev=False, add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="show this help and exit")
    parser.add_argument("--model-path", type=Path, required=True, help="model directory")
    parser.add_argument("--gpus", required=True, help="4 or 8 comma-separated visible GPU ordinals")
    parser.add_argument("--first-frame", type=Path, required=True, help="path to a local or AFS input image")
    parser.add_argument("--text", required=True, help="generation prompt")
    parser.add_argument("--steps", type=int, required=True, help="requested inference steps")
    parser.add_argument("--seed", type=int, required=True, help="random seed")
    parser.add_argument("--num-frames", type=int, required=True, help="output frames (17*n+5, from 124 to 345)")
    parser.add_argument("--width", type=int, required=True, help="canvas width in pixels (multiple of 32)")
    parser.add_argument("--height", type=int, required=True, help="canvas height in pixels (multiple of 32)")

    # The launcher reads stdout as NUL-delimited records, including help.
    if argv in (["-h"], ["--help"]):
        return ["help", parser.format_help()]
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        raise SystemExit(64) from error

    try:
        if args.help:
            raise ValueError("use --help on its own")
        return resolve_generation(args, Path(os.environ["H3_DELIVERY_DIR"]))
    except (OSError, ValueError, RuntimeError) as error:
        parser.print_usage(sys.stderr)
        print(f"run_submission.sh: error: {error}", file=sys.stderr)
        raise SystemExit(64) from None


def resolve_generation(args, root):
    case = json.loads((root / "reference/case.json").read_text(encoding="utf-8"))
    first_frame = args.first_frame.expanduser().resolve()
    model = args.model_path.expanduser().resolve()
    from h3_preflight import validate_model_path

    validate_model_path(model)
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.gpus):
        raise ValueError("--gpus must be a comma-separated list of visible GPU ordinals")
    gpus = [int(index) for index in args.gpus.split(",")]
    if len(gpus) not in (4, 8) or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus requires 4 or 8 distinct visible GPU ordinals")
    generation = {field: getattr(args, flag.replace("-", "_"))
                  for field, flag in GENERATION_OPTIONS.items()}
    if not first_frame.is_file() or first_frame.stat().st_size == 0:
        raise ValueError(f"--first-frame must point to an existing, nonempty image: {first_frame}")
    if not generation["prompt"].strip():
        raise ValueError("--text must contain a prompt")
    if generation["requested_steps"] <= 0:
        raise ValueError("--steps must be positive")
    if not -(2**63) <= generation["seed"] <= 2**64 - 1:
        raise ValueError("--seed is outside the range supported by PyTorch")
    # The locked pipeline requires 5–15 seconds at 24 fps and VAE-aligned frames.
    frames = generation["num_frames"]
    if not 124 <= frames <= 345 or frames % 17 != 5:
        raise ValueError("--num-frames must be 17*n+5, from 124 to 345")
    width, height = generation["width"], generation["height"]
    if any(side <= 0 or side % 32 for side in (width, height)):
        raise ValueError("--width and --height must be positive multiples of 32")
    official_size = (case["media"]["width"], case["media"]["height"])
    reference_case = (
        all(generation[key] == case[key]
            for key in ("prompt", "requested_steps", "seed", "num_frames"))
        and (width, height) == official_size
        and is_official_frame(first_frame, root, case)
    )
    if reference_case:
        verify_reference(root, case)
    expected = dict(frames=frames, fps=case["media"]["fps"], audio_streams=1,
                    width=width, height=height)
    config = dict(generation=generation, gpus=gpus, expected_media=expected,
                  expected_first_frame_size=case["first_frame_size"] if reference_case else None)
    flags = [f"--{flag}={generation[field]}" for field, flag in GENERATION_OPTIONS.items()]
    mode = "check" if reference_case else "native"
    return [mode, str(first_frame), str(model), json.dumps(config),
            ",".join(map(str, gpus)), *flags]


def is_official_frame(path, root, case):
    bundled = (root / case["first_frame"]).resolve(strict=True)
    expected_size = case["first_frame_bytes"]
    if path.stat().st_size != expected_size or bundled.stat().st_size != expected_size:
        return False
    return path == bundled or path.read_bytes() == bundled.read_bytes()


def verify_reference(root, case):
    reference = fingerprint(root / "reference/reference_fl2va.mp4")
    if reference["bytes"] != case["reference_bytes"]:
        raise RuntimeError("Bundled reference size mismatch")
    return dict(video=reference, case=case)


def record_native_attention(path, *, torch_sdpa):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    result["native_attention"]["torch_sdpa"] = torch_sdpa
    write_json(path, result)
    print("H3_NATIVE_ATTENTION", json.dumps(result["native_attention"]), flush=True)


def begin():
    root = Path(os.environ["H3_SOURCE_ROOT"]).resolve()
    config = json.loads(os.environ["H3_SUBMISSION_CONFIG"])
    generation = config["generation"]
    mode = os.environ["H3_SUBMISSION_MODE"]
    image = fingerprint(os.environ["FIRST_FRAME"])
    compare = root / "InfiniLM/examples/minimax_h3_compare.py"
    if not compare.is_file() or compare.stat().st_size == 0:
        raise RuntimeError("Missing or empty official comparator: " + str(compare))
    model = Path(os.environ["MODEL_PATH"]).resolve()
    reference = None
    if mode == "check":
        delivery = Path(os.environ["H3_DELIVERY_DIR"])
        case = json.loads((delivery / "reference/case.json").read_text(encoding="utf-8"))
        if not is_official_frame(Path(image["path"]), root, case):
            raise RuntimeError("Official first frame changed before generation")
        reference = verify_reference(delivery, case)
    result = dict(started_at=now(), mode=mode, first_frame=image, **generation,
        generation_config=config,
        full_model=True, smoke_executed=False, preliminary_warmup_executed=False,
        first_use_jit_allowed=True, native_attention=dict(torch_sdpa=None),
        comparison_overrides=dict(reference_head_batch=0, reference_bf16_math=False),
        source_root=str(root), model_path=str(model),
        model_configs=[fingerprint(model / name) for name in (
            "diffusers/model_index.json", "diffusers/transformer/config.json",
            "diffusers/text_encoder/config.json", "FL2VA/model_index.json")
            if (model / name).is_file()],
        source_identity=source_identity(root), integrity="presence_size_and_media_decode",
        provided_reference=reference,
        native_path=os.environ["H3_NATIVE_VIDEO"], compare_dir=os.environ["OUTPUT_DIR"],
        source_files=[fingerprint(root / name) for name in (
            "run_submission.sh", "scripts/h3_source_stage.py", "scripts/h3_submission_common.sh",
            "scripts/build_hygon.sh", "scripts/h3_bootstrap.py", "scripts/h3_preflight.py",
            "scripts/h3_submission_record.py", "scripts/h3_delivery.py",
            "InfiniLM/examples/minimax_h3.py",
            "InfiniLM/csrc/models/minimax_h3/minimax_h3_transformer.cpp",
            "InfiniLM/csrc/models/qwen3_5/qwen3_5_vision.cpp",
            "InfiniCore/src/infinicore/ops/multi_head_attention/hygon/mha_flashattn_hygon.cc",
            "InfiniCore/src/infiniop/ops/h3_modulation/ninetoothed/h3_modulation.py",
            "InfiniCore/src/infiniop/ops/h3_rms_modulation/ninetoothed/h3_rms_modulation.py",
            "InfiniCore/src/infiniop/ops/h3_qk_norm_rope/ninetoothed/h3_qk_norm_rope.py",
            "InfiniCore/python/infinicore/nn/functional/snake_beta_ninetoothed.py")])
    write_json(os.environ["H3_SUBMISSION_INVOCATION"], result)
    print("H3_SUBMISSION_INVOCATION", json.dumps(result, ensure_ascii=False), flush=True)

def record_formal_generation(path, args, *, first_frame_size, diffusers_version):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    config = result.get("generation_config")
    if config is None:
        return None
    actual = {field: getattr(args, flag.replace("-", "_"))
              for field, flag in GENERATION_OPTIONS.items()}
    if (args.task != "fl2va" or not args.first_frame or args.last_frame is not None
            or actual != config["generation"]
            or [int(index) for index in args.gpus.split(",")] != config["gpus"]
            or Path(args.first_frame).resolve() != Path(result["first_frame"]["path"])
            or Path(args.model_path).resolve() != Path(result["model_path"])):
        raise RuntimeError("Generation arguments differ from the resolved FL2VA invocation")
    check_input(result)
    expected_frame_size = config["expected_first_frame_size"]
    if expected_frame_size is not None and list(first_frame_size) != expected_frame_size:
        raise RuntimeError(f"Official FL2VA first frame must be {expected_frame_size}, got {first_frame_size}")
    result["generation"] = dict(
        **actual, argv=sys.argv, first_frame_size=first_frame_size, diffusers_version=diffusers_version,
        canvas_source="explicit" if args.width is not None else "resolve_canvas_size",
    )
    write_json(path, result)
    expected = config["expected_media"]
    if "width" in expected:
        return expected["width"], expected["height"]
    return None


def video_metadata(path):
    import av
    with av.open(str(path)) as container:
        fps = str(container.streams.video[0].average_rate)
        audio_streams = len(container.streams.audio)
        shapes = set()
        frames = 0
        for frame in container.decode(video=0):
            shapes.add((frame.width, frame.height))
            frames += 1
    if len(shapes) != 1:
        raise RuntimeError("Formal video must decode at one resolution: " + str(path))
    if audio_streams != 1:
        raise RuntimeError("Formal video must have one audio stream: " + str(path))
    with av.open(str(path)) as container:
        audio, = container.streams.audio
        audio_codec = audio.codec_context
        if (audio_codec.name, audio_codec.channels, audio_codec.sample_rate) != ("aac", 2, 32000):
            raise RuntimeError("Formal video must have AAC stereo audio at 32000 Hz")
        samples = sum(frame.samples for frame in container.decode(audio=0))
        if samples <= 0:
            raise RuntimeError("Formal audio stream has no decoded samples")
    width, height = shapes.pop()
    if width % 32 or height % 32:
        raise RuntimeError("Formal video dimensions must be divisible by 32")
    return dict(frames=frames, width=width, height=height, fps=fps, audio_streams=audio_streams,
                audio_codec="aac", audio_channels=2, audio_sample_rate=32000, audio_samples=samples)

def invocation():
    return json.loads(Path(os.environ["H3_SUBMISSION_INVOCATION"]).read_text(encoding="utf-8"))

def check_input(data):
    if fingerprint(data["first_frame"]["path"]) != data["first_frame"]:
        raise RuntimeError("Input changed during this run")

def native_check():
    data = invocation()
    check_input(data)
    media = video_metadata(data["native_path"])
    expected = data["generation_config"]["expected_media"]
    if any(str(media[key]) != str(expected[key]) for key in expected):
        raise RuntimeError(f"Formal FL2VA media mismatch: expected {expected}, got {media}")
    log = Path(os.environ["H3_RUN_DIR"]) / "generation.log"
    # tqdm may leave its status text on the same line as a native record.
    dispatches = re.findall(r"\bH3_ATTENTION_DISPATCH (dit|vision) ([a-z0-9_]+)$",
                            log.read_text(encoding="utf-8"), re.M)
    data["native_attention"]["observed_dispatches"] = {
        component: sorted({backend for name, backend in dispatches if name == component})
        for component in ("dit", "vision")
    }
    data["generation"]["canvas"] = [media["width"], media["height"]]
    write_json(os.environ["H3_SUBMISSION_INVOCATION"], data)
    result = dict(state="complete", at=now(), video=fingerprint(data["native_path"]), media=media)
    write_json(Path(os.environ["H3_RUN_DIR"]) / "native-check.json", result)
    print("H3_NATIVE_CHECK", json.dumps(result, ensure_ascii=False), flush=True)

def check():
    data = invocation()
    check_input(data)
    run = Path(os.environ["H3_RUN_DIR"])
    native = json.loads((run / "native-check.json").read_text(encoding="utf-8"))
    if fingerprint(data["native_path"]) != native["video"]:
        raise RuntimeError("Native video changed after generation")
    output = Path(data["compare_dir"])
    report = parse_report((output / "compare.log").read_text(encoding="utf-8"))
    if not report["size_pass"] or not report["length_pass"]:
        raise RuntimeError("Official Size/Length check failed")
    reference = Path(data["provided_reference"]["video"]["path"])
    if fingerprint(reference) != data["provided_reference"]["video"]:
        raise RuntimeError("Reference changed during comparison")
    ref_media = video_metadata(reference)
    if any(ref_media[k] != native["media"][k] for k in ("frames", "width", "height", "fps")):
        raise RuntimeError("Decoded video specifications differ")
    result = dict(state="complete", checked_at=now(), official_result=report,
        native=native, reference=dict(fingerprint(reference), media=ref_media),
        generated_native_this_workflow=True, generated_reference_this_workflow=False,
        official_native_provided=True, official_same_run_speedup_available=False)
    write_json(run / "evaluation.json", result)
    print("H3_FORMAL_CHECK", json.dumps(result, ensure_ascii=False), flush=True)

def status(rc):
    run = Path(os.environ["H3_RUN_DIR"])
    required = "evaluation.json" if os.environ["H3_SUBMISSION_MODE"] == "check" else "native-check.json"
    if rc == 0 and not (run / required).is_file():
        rc = 1
    write_json(run / "submission-status.json", dict(
        state="complete" if rc == 0 else "failed", pipeline_rc=rc, at=now(),
        mode=os.environ["H3_SUBMISSION_MODE"], afs_destination=os.environ["H3_AFS_OUTPUT_DIR"],
        note="AFS persistence is confirmed separately by saved-manifest.json"))
    return rc

def main():
    if sys.argv[1:2] == ["resolve"]:
        fields = resolve_options(sys.argv[2:])
        sys.stdout.buffer.write(b"".join(os.fsencode(field) + b"\0" for field in fields))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("begin", "native-check", "check", "status"))
    parser.add_argument("--rc", type=int, default=0)
    args = parser.parse_args()
    if args.command == "begin": begin()
    elif args.command == "native-check": native_check()
    elif args.command == "check": check()
    elif args.command == "status": return status(args.rc)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
