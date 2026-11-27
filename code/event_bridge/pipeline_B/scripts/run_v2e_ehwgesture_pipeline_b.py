#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py


DEFAULT_INPUT_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_B/data/input/EHWGesture")
DEFAULT_V2E_BASE_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_B/data/v2e")
DEFAULT_V2E_ROOT = Path(__file__).resolve().parents[4] / "code" / "v2e"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run v2e on Pipeline B EHWGesture RGB-derived PNG frames."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Root containing Pipeline B EHWGesture samples with frames/frame_*.png.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root where v2e synthetic events will be written. Overrides --checkpoint-mode.",
    )
    parser.add_argument(
        "--checkpoint-mode",
        default="without_checkpoint",
        choices=["without_checkpoint", "with_checkpoint"],
        help="Select the Pipeline B v2e output tree.",
    )
    parser.add_argument(
        "--v2e-root",
        type=Path,
        default=DEFAULT_V2E_ROOT,
        help="Path to the v2e repository.",
    )
    parser.add_argument(
        "--sample-id",
        action="append",
        default=[],
        help="Optional sample id to process. Can be passed more than once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional smoke-test limit. 0 processes all selected samples.",
    )
    parser.add_argument(
        "--input-frame-rate",
        type=float,
        default=30.0,
        help="Frame rate of the input PNG sequence.",
    )
    parser.add_argument(
        "--output-width",
        type=int,
        default=320,
        help="Output DVS width.",
    )
    parser.add_argument(
        "--output-height",
        type=int,
        default=240,
        help="Output DVS height.",
    )
    parser.add_argument(
        "--pos-thres",
        type=float,
        default=0.15,
        help="v2e positive contrast threshold.",
    )
    parser.add_argument(
        "--neg-thres",
        type=float,
        default=0.15,
        help="v2e negative contrast threshold.",
    )
    parser.add_argument(
        "--sigma-thres",
        type=float,
        default=0.03,
        help="v2e per-pixel threshold mismatch sigma.",
    )
    parser.add_argument(
        "--dvs-params",
        default="clean",
        choices=["clean", "noisy", "None"],
        help="v2e DVS parameter preset. Use 'None' for custom parameters.",
    )
    parser.add_argument(
        "--use-slomo",
        action="store_true",
        help="Enable v2e SuperSloMo. By default it is disabled.",
    )
    parser.add_argument(
        "--timestamp-resolution",
        type=float,
        default=0.001,
        help="v2e timestamp resolution when SuperSloMo is enabled.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing v2e output folders.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used to run v2e.",
    )
    args = parser.parse_args()
    if args.output_root is None:
        resolution_tag = f"{args.output_width}x{args.output_height}"
        args.output_root = (
            DEFAULT_V2E_BASE_ROOT / args.checkpoint_mode / "EHWGesture" / resolution_tag
        )
    return args


def iter_samples(input_root):
    for metadata_path in sorted(input_root.rglob("metadata.json")):
        sample_dir = metadata_path.parent
        frames_dir = sample_dir / "frames"
        if not any(frames_dir.glob("frame_*.png")):
            continue
        with metadata_path.open("r") as f:
            metadata = json.load(f)
        yield sample_dir, metadata


def output_dir_for_sample_path(output_root, sample_dir, input_root):
    relative = sample_dir.relative_to(input_root)
    return output_root / relative


def is_done(output_dir):
    h5_path = output_dir / "synthetic_events.h5"
    if not h5_path.exists() or h5_path.stat().st_size == 0:
        return False
    try:
        with h5py.File(h5_path, "r") as h5:
            return "events" in h5
    except OSError:
        return False


def build_clean_frame_folder(sample_dir, tmp_dir):
    frames_dir = sample_dir / "frames"
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frames/frame_*.png files found in {sample_dir}")

    clean_dir = tmp_dir / "frames"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for index, frame_path in enumerate(frame_paths):
        link_path = clean_dir / f"{index:08d}.png"
        os.symlink(frame_path.resolve(), link_path)
    return clean_dir, frame_paths


def read_h5_stats(h5_path):
    with h5py.File(h5_path, "r") as h5:
        events = h5["events"]
        count = int(events.shape[0])
        if count:
            first_ts_us = int(events[0, 0])
            last_ts_us = int(events[-1, 0])
        else:
            first_ts_us = None
            last_ts_us = None
    return {
        "event_count": count,
        "first_ts_us": first_ts_us,
        "last_ts_us": last_ts_us,
    }


def run_one(args, sample_dir, metadata):
    final_out = output_dir_for_sample_path(args.output_root, sample_dir, args.input_root)
    if is_done(final_out) and not args.overwrite:
        return "skipped_existing"

    if final_out.exists() and args.overwrite:
        shutil.rmtree(str(final_out))
    final_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="event_bridge_v2e_ehw_b_") as tmp:
        tmp_dir = Path(tmp)
        clean_frames_dir, frame_paths = build_clean_frame_folder(sample_dir, tmp_dir)

        command = [
            str(args.python),
            "v2e.py",
            "-i",
            str(clean_frames_dir),
            "--input_frame_rate",
            f"{args.input_frame_rate:.6f}",
            "--output_folder",
            str(final_out.resolve()),
            "--overwrite",
            "--unique_output_folder",
            "False",
            "--output_width",
            str(args.output_width),
            "--output_height",
            str(args.output_height),
            "--pos_thres",
            str(args.pos_thres),
            "--neg_thres",
            str(args.neg_thres),
            "--sigma_thres",
            str(args.sigma_thres),
            "--dvs_h5",
            "synthetic_events.h5",
            "--skip_video_output",
            "--no_preview",
        ]

        if args.dvs_params != "None":
            command.extend(["--dvs_params", args.dvs_params])

        if args.use_slomo:
            command.extend(
                [
                    "--timestamp_resolution",
                    str(args.timestamp_resolution),
                    "--auto_timestamp_resolution",
                    "False",
                ]
            )
        else:
            command.append("--disable_slomo")

        completed = subprocess.run(
            command,
            cwd=str(args.v2e_root),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (final_out / "v2e_stdout.log").write_text(completed.stdout)

        if completed.returncode != 0:
            raise RuntimeError(
                f"v2e failed for {metadata['sample_id']}. See {final_out / 'v2e_stdout.log'}"
            )

    h5_path = final_out / "synthetic_events.h5"
    if not is_done(final_out):
        raise RuntimeError(f"v2e produced no synthetic_events.h5 for {metadata['sample_id']}")

    source_video = sample_dir / "input_video.mp4"
    source_timestamps = sample_dir / "frames" / "timestamps.txt"
    v2e_metadata = {
        "dataset": "EHWGesture",
        "pipeline": "B",
        "sample_id": metadata["sample_id"],
        "source_input_dir": str(sample_dir),
        "source_video": str(source_video),
        "source_frame_count": len(frame_paths),
        "source_timestamps": str(source_timestamps),
        "v2e_root": str(args.v2e_root),
        "input_frame_rate": args.input_frame_rate,
        "output_width": args.output_width,
        "output_height": args.output_height,
        "pos_thres": args.pos_thres,
        "neg_thres": args.neg_thres,
        "sigma_thres": args.sigma_thres,
        "dvs_params": args.dvs_params,
        "use_slomo": args.use_slomo,
        "timestamp_resolution": args.timestamp_resolution if args.use_slomo else None,
        "synthetic_events_h5": str(h5_path),
        "h5_stats": read_h5_stats(h5_path),
        "command": command,
    }
    with (final_out / "metadata.json").open("w") as f:
        json.dump(v2e_metadata, f, indent=2)

    return "written"


def main():
    args = parse_args()
    selected_ids = set(args.sample_id)
    samples = []
    for sample_dir, metadata in iter_samples(args.input_root):
        if selected_ids and metadata["sample_id"] not in selected_ids:
            continue
        samples.append((sample_dir, metadata))

    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise RuntimeError("No samples selected")

    written = 0
    skipped = 0
    for index, (sample_dir, metadata) in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] {metadata['sample_id']}", flush=True)
        status = run_one(args, sample_dir, metadata)
        if status == "written":
            written += 1
        else:
            skipped += 1

    print(f"Written synthetic event files: {written}")
    print(f"Skipped synthetic event files: {skipped}")
    print(f"Output root: {args.output_root}")


if __name__ == "__main__":
    main()
