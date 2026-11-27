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
import numpy as np


DEFAULT_INPUT_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_A/data/input/DVS128")
DEFAULT_OUTPUT_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_A/data/rpg_e2vid/DVS128")
DEFAULT_RPG_E2VID_ROOT = Path(__file__).resolve().parents[4] / "code" / "e2vid"
DEFAULT_MODEL = Path(os.environ["E2VID_CHECKPOINT"]) if os.environ.get("E2VID_CHECKPOINT") else None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RPG_E2VID reconstruction for DVS128 Pipeline A inputs."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Root containing extracted DVS128 samples with events.h5.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root where reconstructed frames will be written.",
    )
    parser.add_argument(
        "--rpg-e2vid-root",
        type=Path,
        default=DEFAULT_RPG_E2VID_ROOT,
        help="Path to the RPG_E2VID repository.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        required=DEFAULT_MODEL is None,
        help="Path to E2VID checkpoint. Set E2VID_CHECKPOINT or pass this option.",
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
        "--fixed-duration-ms",
        type=float,
        default=33.33,
        help="Fixed E2VID event-window duration in milliseconds.",
    )
    parser.add_argument(
        "--no-auto-hdr",
        action="store_true",
        help="Disable E2VID auto HDR.",
    )
    parser.add_argument(
        "--keep-event-txt",
        action="store_true",
        help="Keep the temporary E2VID events.txt file in each output folder.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing reconstruction folders.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used to run RPG_E2VID.",
    )
    return parser.parse_args()


def iter_samples(input_root):
    for events_h5 in sorted(input_root.rglob("events.h5")):
        sample_dir = events_h5.parent
        metadata_path = sample_dir / "metadata.json"
        if not metadata_path.exists():
            raise RuntimeError(f"Missing metadata.json next to {events_h5}")
        with metadata_path.open("r") as f:
            metadata = json.load(f)
        yield sample_dir, events_h5, metadata


def output_dir_for(output_root, metadata):
    return (
        output_root
        / metadata["condition"]
        / metadata["subject"]
        / metadata["sample_id"]
    )


def is_done(output_dir):
    timestamps = output_dir / "timestamps.txt"
    if not timestamps.exists():
        return False
    return any(output_dir.glob("frame_*.png"))


def write_e2vid_txt(events_h5, txt_path):
    with h5py.File(events_h5, "r") as h5:
        t_sec = h5["t_sec"][:]
        x = h5["x"][:]
        y = h5["y"][:]
        p = h5["p"][:]
        width = int(h5.attrs["sensor_width"])
        height = int(h5.attrs["sensor_height"])

    with txt_path.open("w") as f:
        f.write(f"{width} {height}\n")
        data = np.column_stack((t_sec, x, y, p))
        np.savetxt(f, data, fmt=["%.12f", "%d", "%d", "%d"], delimiter=" ")


def copy_reconstruction(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for path in src_dir.iterdir():
        target = dst_dir / path.name
        if path.is_dir():
            if target.exists():
                shutil.rmtree(str(target))
            shutil.copytree(str(path), str(target))
        else:
            shutil.copy2(str(path), str(target))


def run_one(args, sample_dir, events_h5, metadata):
    final_out = output_dir_for(args.output_root, metadata)
    if is_done(final_out) and not args.overwrite:
        return "skipped_existing"

    if final_out.exists() and args.overwrite:
        shutil.rmtree(str(final_out))

    with tempfile.TemporaryDirectory(prefix="event_bridge_e2vid_") as tmp:
        tmp_dir = Path(tmp)
        events_txt = tmp_dir / "events.txt"
        recon_parent = tmp_dir / "reconstruction"
        dataset_name = metadata["sample_id"]
        temp_recon_dir = recon_parent / dataset_name

        write_e2vid_txt(events_h5, events_txt)

        command = [
            str(args.python),
            "run_reconstruction.py",
            "-c",
            str(args.model.resolve()),
            "-i",
            str(events_txt),
            "--output_folder",
            str(recon_parent),
            "--dataset_name",
            dataset_name,
            "--fixed_duration",
            "-T",
            f"{args.fixed_duration_ms:.6f}",
        ]
        if not args.no_auto_hdr:
            command.append("--auto_hdr")

        log_text = ""
        try:
            completed = subprocess.run(
                command,
                cwd=str(args.rpg_e2vid_root),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            log_text = completed.stdout
        except Exception as exc:
            log_text = f"Failed to launch RPG_E2VID: {exc}\n"
            completed = None

        final_out.mkdir(parents=True, exist_ok=True)
        (final_out / "e2vid_stdout.log").write_text(log_text)

        if completed is None or completed.returncode != 0:
            raise RuntimeError(
                f"E2VID failed for {metadata['sample_id']}. See {final_out / 'e2vid_stdout.log'}"
            )
        if not is_done(temp_recon_dir):
            raise RuntimeError(f"E2VID produced no frames for {metadata['sample_id']}")

        copy_reconstruction(temp_recon_dir, final_out)
        if args.keep_event_txt:
            shutil.copy2(str(events_txt), str(final_out / "events.txt"))

    recon_metadata = {
        "dataset": "DVS128",
        "sample_id": metadata["sample_id"],
        "source_input_dir": str(sample_dir),
        "source_events_h5": str(events_h5),
        "rpg_e2vid_root": str(args.rpg_e2vid_root),
        "model": str(args.model),
        "fixed_duration_ms": args.fixed_duration_ms,
        "auto_hdr": not args.no_auto_hdr,
        "frame_count": len(list(final_out.glob("frame_*.png"))),
        "command": command,
    }
    with (final_out / "metadata.json").open("w") as f:
        json.dump(recon_metadata, f, indent=2)

    return "written"


def main():
    args = parse_args()
    selected_ids = set(args.sample_id)
    samples = []
    for sample_dir, events_h5, metadata in iter_samples(args.input_root):
        if selected_ids and metadata["sample_id"] not in selected_ids:
            continue
        samples.append((sample_dir, events_h5, metadata))

    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise RuntimeError("No samples selected")

    written = 0
    skipped = 0
    for index, (sample_dir, events_h5, metadata) in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] {metadata['sample_id']}")
        status = run_one(args, sample_dir, events_h5, metadata)
        if status == "written":
            written += 1
        else:
            skipped += 1

    print(f"Written reconstructions: {written}")
    print(f"Skipped reconstructions: {skipped}")
    print(f"Output root: {args.output_root}")


if __name__ == "__main__":
    main()
